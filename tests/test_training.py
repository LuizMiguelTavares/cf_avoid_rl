"""Tests for the training records, the checkpoints and a whole (tiny) experiment."""

import csv
import dataclasses

import jax
import numpy as np
import pytest
from scenario_helpers import load, make_env, make_scenario

from cf_avoid_rl.config import (
    ArenaConfig,
    DroneConfig,
    ExperimentConfig,
    PPOConfig,
    RewardConfig,
    SensorConfig,
    TaskConfig,
    TrainConfig,
)
from cf_avoid_rl.tasks.scenarios import save_bank, stack_scenarios
from cf_avoid_rl.training.experiment import (
    CHECKPOINT,
    load_checkpoint,
    load_networks,
    previous_wall_time,
    run_experiment,
    save_checkpoint,
    seed_keys,
)
from cf_avoid_rl.training.logger import TrainingLogger
from cf_avoid_rl.training.ppo_trainer import PPOTrainer

TINY_PPO = {
    "num_envs": 4,
    "rollout_steps": 8,
    "num_minibatches": 2,
    "update_epochs": 1,
    "hidden_sizes": [16, 16],
}


def tiny_bank():
    return stack_scenarios(
        [
            make_scenario(0, [-2.0, 0.0, 1.5], [2.0, 0.0, 1.5]),
            make_scenario(0, [0.0, -1.0, 1.0], [0.0, 1.0, 2.0]),
        ]
    )


def read_csv(path) -> list[dict]:
    with open(path) as file:
        return list(csv.DictReader(file))


def test_logger_writes_csv_files(tmp_path):
    logger = TrainingLogger(tmp_path, ["first", "second"], "test", {}, "project", "disabled")
    logger.log_training(0, [{"iteration": 1, "environment_steps": 10, "reward": 0.5}])
    logger.log_training(1, [{"iteration": 1, "environment_steps": 10, "reward": 0.7}])
    logger.log_evaluation(1, 10, [{"obstacles": 0, "scenarios": 2, "reached_goal_rate": 1.0}])
    logger.close()

    metrics = read_csv(tmp_path / "metrics.csv")
    assert [(row["seed"], row["reward"]) for row in metrics] == [
        ("first", "0.5"),
        ("second", "0.7"),
    ]
    assert read_csv(tmp_path / "evaluations.csv")[0]["reached_goal_rate"] == "1.0"


def test_logger_refuses_rows_with_other_columns(tmp_path):
    logger = TrainingLogger(tmp_path, ["first"], "test", {}, "project", "disabled")
    logger.log_training(0, [{"iteration": 1, "environment_steps": 10, "reward": 0.5}])
    with pytest.raises(ValueError, match="other columns"):
        logger.log_training(0, [{"iteration": 2, "environment_steps": 20, "wall_time": 1.0}])


def test_previous_wall_time(tmp_path):
    assert previous_wall_time(tmp_path) == 0.0  # new run
    (tmp_path / "metrics.csv").write_text("iteration,reward\n1,0.5\n")
    assert previous_wall_time(tmp_path) == 0.0  # run logged before the column existed
    (tmp_path / "metrics.csv").write_text("iteration,wall_time\n1,12.5\n2,30.0\n")
    assert previous_wall_time(tmp_path) == 30.0


def test_load_networks_starts_a_new_run_from_another_runs_networks(tmp_path):
    config = dataclasses.replace(load("ppo", "default", PPOConfig), **TINY_PPO)
    trainer = PPOTrainer(make_env(tiny_bank(), 4), config)
    agent_keys, environment_keys = seed_keys([0, 1], stream=0), seed_keys([0, 1], stream=1)
    trained, _ = trainer.train_seeds(trainer.init_seeds(agent_keys, environment_keys), 2)
    save_checkpoint(tmp_path / CHECKPOINT, trained)

    other_keys = seed_keys([5, 6], stream=0), seed_keys([5, 6], stream=1)
    fresh = trainer.init_seeds(*other_keys)
    started = load_networks(tmp_path / CHECKPOINT, fresh)
    for name in ("params", "normalizer"):
        jax.tree.map(np.testing.assert_array_equal, getattr(started, name), getattr(trained, name))
    for name in ("optimizer_state", "iteration", "curriculum"):
        jax.tree.map(np.testing.assert_array_equal, getattr(started, name), getattr(fresh, name))

    reset = load_networks(tmp_path / CHECKPOINT, fresh, reset_action_std_to=0.5)
    np.testing.assert_allclose(np.exp(reset.params.actor["params"]["log_std"]), 0.5, rtol=1e-6)
    np.testing.assert_array_equal(
        reset.params.actor["params"]["Dense_0"]["kernel"],
        trained.params.actor["params"]["Dense_0"]["kernel"],
    )

    three_seeds = trainer.init_seeds(seed_keys([0, 1, 2], stream=0), seed_keys([0, 1, 2], stream=1))
    with pytest.raises(ValueError, match="number of seeds"):
        load_networks(tmp_path / CHECKPOINT, three_seeds)


def test_checkpoint_round_trip(tmp_path):
    config = dataclasses.replace(load("ppo", "default", PPOConfig), **TINY_PPO)
    trainer = PPOTrainer(make_env(tiny_bank(), 4), config)
    agent_keys, environment_keys = seed_keys([0, 1], stream=0), seed_keys([0, 1], stream=1)
    trained, _ = trainer.train_seeds(trainer.init_seeds(agent_keys, environment_keys), 2)

    save_checkpoint(tmp_path / CHECKPOINT, trained)
    restored = load_checkpoint(
        tmp_path / CHECKPOINT, trainer.init_seeds(agent_keys, environment_keys)
    )

    for name in ("params", "optimizer_state", "normalizer", "iteration", "curriculum"):
        jax.tree.map(np.testing.assert_array_equal, getattr(restored, name), getattr(trained, name))
    np.testing.assert_array_equal(
        jax.random.key_data(restored.key), jax.random.key_data(trained.key)
    )
    np.testing.assert_array_equal(restored.env_state.level, trained.env_state.level)


@pytest.mark.slow
def test_experiment_runs_and_resumes(tmp_path):
    save_bank(tmp_path / "train.npz", tiny_bank(), {})
    save_bank(tmp_path / "evaluation.npz", tiny_bank(), {})
    experiment = ExperimentConfig(
        name="test",
        agent_seeds=[0, 1],
        environment_seeds=[0, 1],
        total_steps=128,  # 4 iterations of 4 environments x 8 steps
        iterations_per_chunk=2,
        evaluation_every_steps=64,
        level=0,
        curriculum=True,
        curriculum_threshold=0.8,
        curriculum_smoothing=0.2,
        curriculum_min_iterations=5,
        deterministic=False,
        device="cpu",
        train_bank=str(tmp_path / "train.npz"),
        evaluation_bank=str(tmp_path / "evaluation.npz"),
        wandb_project="cf_avoid_rl",
        wandb_mode="disabled",
        resume=None,
        initialize_from=None,
        reset_action_std=False,
    )
    config = TrainConfig(
        drone=load("drone", "cf21B_500", DroneConfig),
        arena=load("arena", "lab", ArenaConfig),
        sensor=load("sensor", "omni", SensorConfig),
        task=load("task", "obstacle_avoidance", TaskConfig),
        reward=load("reward", "first_training", RewardConfig),
        ppo=dataclasses.replace(load("ppo", "default", PPOConfig), **TINY_PPO),
        experiment=experiment,
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    run_experiment(config, run_dir)
    assert len(read_csv(run_dir / "metrics.csv")) == 4 * 2  # iterations x seeds
    assert len(read_csv(run_dir / "evaluations.csv")) == 2 * 2  # evaluations x seeds
    assert (run_dir / CHECKPOINT).exists()
    assert (run_dir / "final_evaluation" / "agent0-environment0" / "trajectories.npz").exists()

    # Asking for more steps continues from the checkpoint instead of starting over.
    run_experiment(
        dataclasses.replace(config, experiment=dataclasses.replace(experiment, total_steps=192)),
        run_dir,
    )
    metrics = read_csv(run_dir / "metrics.csv")
    assert len(metrics) == 6 * 2
    for seed in ("agent0-environment0", "agent1-environment1"):
        iterations = [int(row["iteration"]) for row in metrics if row["seed"] == seed]
        assert iterations == [1, 2, 3, 4, 5, 6]
        wall_times = [float(row["wall_time"]) for row in metrics if row["seed"] == seed]
        assert wall_times == sorted(wall_times)  # the resumed run keeps counting

    # A new run can start from the networks of this one.
    new_dir = tmp_path / "new_run"
    new_dir.mkdir()
    run_experiment(
        dataclasses.replace(
            config,
            experiment=dataclasses.replace(
                experiment, initialize_from=str(run_dir), reset_action_std=True
            ),
        ),
        new_dir,
    )
    metrics = read_csv(new_dir / "metrics.csv")
    iterations = [int(row["iteration"]) for row in metrics if row["seed"] == "agent0-environment0"]
    assert iterations == [1, 2, 3, 4]  # a new run: the iteration count starts again
