"""One training experiment: several seeds trained in parallel, logged, evaluated and checkpointed.

Call `run_experiment` before anything else runs on JAX: it switches on deterministic GPU kernels,
and XLA reads that setting only when it starts.
"""

import csv
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from cf_avoid_rl.config import TrainConfig
from cf_avoid_rl.envs.obstacle_avoidance_env import ObstacleAvoidanceEnv
from cf_avoid_rl.evaluation import run_evaluation, save_evaluation
from cf_avoid_rl.tasks.scenarios import load_bank
from cf_avoid_rl.training.curriculum import CurriculumSettings
from cf_avoid_rl.training.logger import TrainingLogger
from cf_avoid_rl.training.ppo_trainer import PPOTrainer, TrainingState

CHECKPOINT = "checkpoint.msgpack"


def use_deterministic_gpu_kernels() -> None:
    """Identical results in every process (by default XLA picks GPU kernels per process)."""
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_gpu_deterministic_ops" not in flags:
        os.environ["XLA_FLAGS"] = f"{flags} --xla_gpu_deterministic_ops=true".strip()


def seed_keys(seeds: list[int], stream: int) -> jax.Array:
    """One random key per seed. The stream keeps agent seed 0 and environment seed 0 apart."""
    return jnp.stack([jax.random.fold_in(jax.random.key(seed), stream) for seed in seeds])


def of_seed(tree, seed: int):
    """The part of a tree stacked along a leading seed axis that belongs to one seed."""
    return jax.tree.map(lambda values: values[seed], tree)


def checkpoint_contents(states: TrainingState) -> dict:
    """What a checkpoint keeps: everything but the environments, which restart fresh."""
    return {
        "params": states.params,
        "optimizer_state": states.optimizer_state,
        "normalizer": states.normalizer,
        "key": jax.random.key_data(states.key),
        "iteration": states.iteration,
        "curriculum": states.curriculum,
        "level": states.env_state.level,
    }


def save_checkpoint(path: Path, states: TrainingState) -> None:
    path.write_bytes(serialization.to_bytes(checkpoint_contents(states)))


def load_checkpoint(path: Path, states: TrainingState) -> TrainingState:
    """Put a saved checkpoint into freshly initialized states of the same seeds."""
    contents = serialization.from_bytes(checkpoint_contents(states), path.read_bytes())
    return states.replace(
        params=contents["params"],
        optimizer_state=contents["optimizer_state"],
        normalizer=contents["normalizer"],
        key=jax.random.wrap_key_data(contents["key"]),
        iteration=contents["iteration"],
        curriculum=contents["curriculum"],
        env_state=states.env_state.replace(level=contents["level"]),
    )


def load_networks(
    path: Path, states: TrainingState, reset_action_std_to: float | None = None
) -> TrainingState:
    """Start from the networks and observation normalization of another run's checkpoint.

    Seed i takes the networks of the other run's seed i. Everything else stays freshly initialized:
    optimizer, iteration, curriculum and environments. With `reset_action_std_to`, the action
    standard deviation starts again at that value instead of the one the other run learned.
    """
    contents = serialization.from_bytes(checkpoint_contents(states), path.read_bytes())
    fresh_shapes = jax.tree.map(np.shape, (states.params, states.normalizer))
    loaded_shapes = jax.tree.map(np.shape, (contents["params"], contents["normalizer"]))
    if fresh_shapes != loaded_shapes:
        raise ValueError(f"{path} has other networks or another number of seeds than this run")
    params = contents["params"]
    if reset_action_std_to is not None:
        actor = params.actor["params"]
        log_std = jnp.full_like(actor["log_std"], np.log(reset_action_std_to))
        params = params.replace(actor={**params.actor, "params": {**actor, "log_std": log_std}})
    return states.replace(params=params, normalizer=contents["normalizer"])


def previous_wall_time(run_dir: Path) -> float:
    """Seconds of training already logged in the run folder: 0 for a new run."""
    path = run_dir / "metrics.csv"
    if not path.exists():
        return 0.0
    last_row = {}
    with open(path, newline="") as file:
        for last_row in csv.DictReader(file):
            pass
    return float(last_row.get("wall_time", 0.0))


def run_experiment(config: TrainConfig, run_dir: Path) -> None:
    """Train every seed of the experiment; continue from `run_dir`'s checkpoint if there is one."""
    experiment, ppo = config.experiment, config.ppo
    if experiment.deterministic:
        use_deterministic_gpu_kernels()
    if len(experiment.agent_seeds) != len(experiment.environment_seeds):
        raise ValueError("agent_seeds and environment_seeds must have the same length")

    environment_configs = {
        "drone": config.drone,
        "arena": config.arena,
        "sensor": config.sensor,
        "task": config.task,
        "reward": config.reward,
    }
    train_bank, _ = load_bank(Path(experiment.train_bank))
    env = ObstacleAvoidanceEnv(
        **environment_configs, bank=train_bank, num_envs=ppo.num_envs, device=experiment.device
    )
    curriculum = None
    if experiment.curriculum:
        curriculum = CurriculumSettings(
            experiment.curriculum_threshold,
            experiment.curriculum_smoothing,
            experiment.curriculum_min_iterations,
        )
    trainer = PPOTrainer(env, ppo, curriculum)
    evaluation_bank, _ = load_bank(Path(experiment.evaluation_bank))
    evaluation_env = ObstacleAvoidanceEnv(
        **environment_configs,
        bank=evaluation_bank,
        num_envs=len(evaluation_bank.level),
        device=experiment.device,
    )

    @jax.jit
    def evaluate_seeds(states: TrainingState):
        """Every seed's deterministic policy on every evaluation scenario."""

        def evaluate_one(params, normalizer):
            policy = trainer.agent.deterministic_policy(params, normalizer)
            return run_evaluation(evaluation_env, policy, jax.random.key(0))

        return jax.vmap(evaluate_one)(states.params, states.normalizer)

    states = trainer.init_seeds(
        seed_keys(experiment.agent_seeds, stream=0),
        seed_keys(experiment.environment_seeds, stream=1),
        experiment.level,
    )
    if (run_dir / CHECKPOINT).exists():  # resuming this run comes before initialize_from
        states = load_checkpoint(run_dir / CHECKPOINT, states)
    elif experiment.initialize_from:
        states = load_networks(
            Path(experiment.initialize_from) / CHECKPOINT,
            states,
            ppo.initial_action_std if experiment.reset_action_std else None,
        )

    seed_names = [
        f"agent{agent}-environment{environment}"
        for agent, environment in zip(experiment.agent_seeds, experiment.environment_seeds)
    ]
    logger = TrainingLogger(
        run_dir,
        seed_names,
        experiment.name,
        asdict(config),
        experiment.wandb_project,
        experiment.wandb_mode,
    )

    obstacle_counts = config.task.scenarios.obstacle_counts
    steps_per_iteration = ppo.num_envs * ppo.rollout_steps
    chunk = experiment.iterations_per_chunk
    total_iterations = math.ceil(experiment.total_steps / steps_per_iteration / chunk) * chunk
    iteration = int(states.iteration[0])
    next_evaluation = (iteration * steps_per_iteration // experiment.evaluation_every_steps + 1) * (
        experiment.evaluation_every_steps
    )
    began = time.perf_counter() - previous_wall_time(run_dir)  # a resumed run keeps counting

    while iteration < total_iterations:
        states, metrics = trainer.train_seeds(states, num_iterations=chunk)
        metrics = jax.device_get(metrics)  # each entry: (seeds, iterations of the chunk)
        elapsed = time.perf_counter() - began
        for seed in range(len(seed_names)):
            rows = [
                {
                    "iteration": iteration + step + 1,
                    "environment_steps": (iteration + step + 1) * steps_per_iteration,
                    "wall_time": elapsed,  # seconds, at the end of the chunk
                    "obstacles": obstacle_counts[int(metrics["level"][seed, step])],
                    **{name: float(values[seed, step]) for name, values in metrics.items()},
                }
                for step in range(chunk)
            ]
            logger.log_training(seed, rows)
        iteration += chunk
        steps = iteration * steps_per_iteration
        print(
            f"{steps / 1e6:7.1f} M steps per seed, {elapsed / 60:5.1f} min | success "
            f"{np.nanmean(metrics['reached_goal_rate'][:, -1]):4.0%}, collision "
            f"{np.nanmean(metrics['collided_rate'][:, -1]):4.0%}, left arena "
            f"{np.nanmean(metrics['left_arena_rate'][:, -1]):4.0%} (mean of {len(seed_names)} seeds) | "
            f"obstacles {[obstacle_counts[level] for level in metrics['level'][:, -1]]}",
            flush=True,
        )

        finished = iteration >= total_iterations
        if steps >= next_evaluation or finished:
            results = jax.device_get(evaluate_seeds(states))
            for seed, name in enumerate(seed_names):
                seed_results = of_seed(results, seed)
                folder = run_dir / ("final_evaluation" if finished else "last_evaluation") / name
                summary = save_evaluation(
                    folder, seed_results, evaluation_bank, Path(experiment.evaluation_bank), env.dt
                )
                logger.log_evaluation(seed, steps, summary)
            success = np.mean(results.outcome == 0)
            print(f"  evaluation: {success:.0%} of the goals reached (all levels, all seeds)")
            save_checkpoint(run_dir / CHECKPOINT, states)
            while next_evaluation <= steps:
                next_evaluation += experiment.evaluation_every_steps

    logger.close()
