"""PPO training, compiled whole: rollout, GAE and update for many iterations in one `lax.scan`.

Adapted from figure8/train_ppo.py of crazyflow_experiments (MIT license, LearnSysLab), with one
fix: a step cut by the time limit is left out of the GAE instead of being treated as a termination
(docs/design.md, section 6.6).
"""

import jax
import jax.numpy as jnp
import optax
from flax import struct
from jax import Array

from cf_avoid_rl.agents.ppo import (
    PPO,
    AgentParams,
    ObservationNormalizer,
    new_normalizer,
    normalize,
    update_normalizer,
)
from cf_avoid_rl.config import PPOConfig
from cf_avoid_rl.envs.obstacle_avoidance_env import EnvState, ObstacleAvoidanceEnv
from cf_avoid_rl.training.curriculum import (
    CurriculumProgress,
    CurriculumSettings,
    advance,
    new_progress,
)

ACTION_NAMES = ("roll_rate", "pitch_rate", "yaw_rate", "collective_acceleration")
ACTION_SIZE = len(ACTION_NAMES)


@struct.dataclass
class TrainingState:
    params: AgentParams
    optimizer_state: optax.OptState
    normalizer: ObservationNormalizer
    env_state: EnvState
    observation: Array  # raw observation of every environment
    key: Array
    iteration: Array
    curriculum: CurriculumProgress  # the level itself is env_state.level


@struct.dataclass
class Rollout:
    """The experience of one iteration, with leading axes (steps, environments)."""

    observation: Array  # normalized, as the networks saw it
    action: Array
    log_prob: Array
    value: Array
    reward: Array
    terminated: Array
    truncated: Array


def compute_gae(
    rollout: Rollout, bootstrap_value: Array, gamma: float, gae_lambda: float
) -> tuple[Array, Array]:
    """Advantages and returns (Schulman et al.'s GAE, with Brax's handling of time limits).

    A terminated step has no future value. A truncated step gets advantage 0 and stops the sum, since
    the next observation already belongs to the new episode; the step before it bootstraps from the
    last observation of the cut episode. `bootstrap_value` is the value after the last step.
    """
    keep = 1.0 - rollout.truncated
    not_terminated = 1.0 - rollout.terminated
    next_value = jnp.concatenate([rollout.value[1:], bootstrap_value[None]])
    delta = (rollout.reward + gamma * not_terminated * next_value - rollout.value) * keep

    def backward(advantage_after: Array, step: tuple) -> tuple[Array, Array]:
        delta, not_terminated, keep = step
        advantage = delta + gamma * gae_lambda * not_terminated * keep * advantage_after
        return advantage, advantage

    _, advantage = jax.lax.scan(
        backward, jnp.zeros_like(bootstrap_value), (delta, not_terminated, keep), reverse=True
    )
    return advantage, advantage + rollout.value


def episode_sums(info: dict, terminated: Array, truncated: Array) -> dict:
    """Per-step totals of the episodes that ended in this step, for the training logs."""
    ended = terminated | truncated
    reached = info["reached_goal"]
    clearance_known = ended & jnp.isfinite(info["min_clearance"])
    return {
        "ended": jnp.sum(ended),
        "reached_goal": jnp.sum(reached),
        "collided": jnp.sum(info["collided"]),
        "left_arena": jnp.sum(info["left_arena"]),
        "timed_out": jnp.sum(truncated),
        "episode_time": jnp.sum(jnp.where(ended, info["episode_time"], 0.0)),
        "path_efficiency": jnp.sum(jnp.where(reached, info["path_efficiency"], 0.0)),
        "clearance_known": jnp.sum(clearance_known),
        "min_clearance": jnp.sum(jnp.where(clearance_known, info["min_clearance"], 0.0)),
        **{f"reward/{name}": jnp.mean(term) for name, term in info["reward_terms"].items()},
    }


def episode_metrics(sums: dict) -> dict:
    """Rates and means over the episodes that ended during an iteration (NaN if none did)."""
    ended = sums["ended"]
    metrics = {
        f"{name}_rate": sums[name] / ended
        for name in ("reached_goal", "collided", "left_arena", "timed_out")
    }
    metrics["episodes"] = ended
    metrics["episode_time"] = sums["episode_time"] / ended
    metrics["path_efficiency"] = sums["path_efficiency"] / sums["reached_goal"]
    metrics["min_clearance"] = sums["min_clearance"] / sums["clearance_known"]
    metrics.update({name: value for name, value in sums.items() if name.startswith("reward/")})
    return metrics


class PPOTrainer:
    """Trains a PPO agent on the obstacle avoidance environment."""

    def __init__(
        self,
        env: ObstacleAvoidanceEnv,
        config: PPOConfig,
        curriculum: CurriculumSettings | None = None,
    ):
        """Without curriculum settings, the training stays at the level it starts at."""
        if env.num_envs != config.num_envs:
            raise ValueError("The environment must have config.num_envs environments")
        if (config.num_envs * config.rollout_steps) % config.num_minibatches != 0:
            raise ValueError("The batch must split into equal minibatches")
        self.env = env
        self.config = config
        self.curriculum = curriculum
        self.agent = PPO(env.observation_size, ACTION_SIZE, config)
        self.train = jax.jit(self.run_iterations, static_argnames="num_iterations")
        self.train_seeds = jax.jit(self.run_iterations_for_seeds, static_argnames="num_iterations")
        self.reset_environments = jax.jit(env.reset)

    def init(self, agent_key: Array, environment_key: Array, level: int = 0) -> TrainingState:
        """New networks and fresh environments at the given curriculum level.

        The agent key draws the networks, the actions and the minibatches; the environment key
        draws the scenarios. Keeping them apart lets one vary without the other.
        """
        params_key, key = jax.random.split(agent_key)
        params = self.agent.init(params_key)
        env_state, observation = self.reset_environments(environment_key, level)
        return TrainingState(
            params=params,
            optimizer_state=self.agent.optimizer.init(params),
            normalizer=new_normalizer(self.env.observation_size),
            env_state=env_state,
            observation=observation,
            key=key,
            iteration=jnp.array(0),
            curriculum=new_progress(),
        )

    def init_seeds(
        self, agent_keys: Array, environment_keys: Array, level: int = 0
    ) -> TrainingState:
        """One training state per pair of keys, stacked along a leading seed axis."""
        return jax.jit(jax.vmap(lambda agent, environment: self.init(agent, environment, level)))(
            agent_keys, environment_keys
        )

    def run_iterations(self, state: TrainingState, num_iterations: int) -> tuple:
        """Several training iterations; returns the new state and the metrics of each."""
        return jax.lax.scan(lambda state, _: self.iteration(state), state, None, num_iterations)

    def run_iterations_for_seeds(self, states: TrainingState, num_iterations: int) -> tuple:
        """`run_iterations` for every seed at once (leading seed axis), in parallel on the device."""
        return jax.vmap(lambda state: self.run_iterations(state, num_iterations))(states)

    def iteration(self, state: TrainingState) -> tuple[TrainingState, dict]:
        """Collect a rollout, compute the advantages and update the networks."""
        state, rollout, sums = self.collect(state)
        observation = normalize(state.normalizer, state.observation)
        bootstrap_value = self.agent.value(state.params, observation)
        advantage, returns = compute_gae(
            rollout, bootstrap_value, self.config.gamma, self.config.gae_lambda
        )
        state, losses = self.update(state, rollout, advantage, returns)
        metrics = {**losses, **episode_metrics(sums), "reward": jnp.mean(rollout.reward)}
        metrics["level"] = state.env_state.level
        if self.curriculum is not None:
            progress, level = advance(
                state.curriculum,
                state.env_state.level,
                metrics["reached_goal_rate"],
                self.curriculum.threshold,
                self.curriculum.smoothing,
                self.curriculum.min_iterations,
                max_level=self.env.num_levels - 1,
            )
            # New episodes draw their scenarios at the new level; running ones finish as they are.
            state = state.replace(
                curriculum=progress, env_state=state.env_state.replace(level=level)
            )
            metrics["curriculum_success_average"] = progress.success_average
        return state.replace(iteration=state.iteration + 1), metrics

    def collect(self, state: TrainingState) -> tuple[TrainingState, Rollout, dict]:
        """Run the stochastic policy for `rollout_steps` steps in every environment."""

        def step(carry: tuple, _) -> tuple:
            env_state, observation, normalizer, key = carry
            normalizer = update_normalizer(normalizer, observation)
            normalized = normalize(normalizer, observation)
            key, action_key = jax.random.split(key)
            action, log_prob, value = self.agent.sample_action(state.params, normalized, action_key)
            env_state, next_observation, reward, terminated, truncated, info = self.env.step(
                env_state, action
            )
            experience = Rollout(
                observation=normalized,
                action=action,
                log_prob=log_prob,
                value=value,
                reward=reward,
                terminated=terminated.astype(jnp.float32),
                truncated=truncated.astype(jnp.float32),
            )
            return (env_state, next_observation, normalizer, key), (
                experience,
                episode_sums(info, terminated, truncated),
            )

        carry = (state.env_state, state.observation, state.normalizer, state.key)
        carry, (rollout, sums) = jax.lax.scan(step, carry, None, self.config.rollout_steps)
        env_state, observation, normalizer, key = carry
        # Counts add up over the steps; reward terms are already means, so average them.
        sums = {
            name: jnp.mean(values) if name.startswith("reward/") else jnp.sum(values)
            for name, values in sums.items()
        }
        state = state.replace(
            env_state=env_state, observation=observation, normalizer=normalizer, key=key
        )
        return state, rollout, sums

    def update(
        self, state: TrainingState, rollout: Rollout, advantage: Array, returns: Array
    ) -> tuple[TrainingState, dict]:
        """Several epochs of minibatch gradient steps on the PPO loss."""
        keep = 1.0 - rollout.truncated
        kept = jnp.maximum(jnp.sum(keep), 1.0)
        mean = jnp.sum(advantage * keep) / kept
        std = jnp.sqrt(jnp.sum((advantage - mean) ** 2 * keep) / kept)
        batch = {
            "observation": rollout.observation,
            "action": rollout.action,
            "log_prob": rollout.log_prob,
            "advantage": (advantage - mean) / (std + 1e-8) * keep,
            "return": returns,
            "keep": keep,
        }
        batch = jax.tree.map(lambda values: values.reshape((-1,) + values.shape[2:]), batch)
        size = rollout.reward.size

        def epoch(carry: tuple, key: Array) -> tuple:
            order = jax.random.permutation(key, size)
            minibatches = jax.tree.map(
                lambda values: values[order].reshape(
                    (self.config.num_minibatches, -1) + values.shape[1:]
                ),
                batch,
            )

            def minibatch_step(carry: tuple, minibatch: dict) -> tuple:
                params, optimizer_state = carry
                gradients, metrics = jax.grad(self.agent.loss, has_aux=True)(params, minibatch)
                updates, optimizer_state = self.agent.optimizer.update(
                    gradients, optimizer_state, params
                )
                return (optax.apply_updates(params, updates), optimizer_state), metrics

            return jax.lax.scan(minibatch_step, carry, minibatches)

        key, *epoch_keys = jax.random.split(state.key, self.config.update_epochs + 1)
        (params, optimizer_state), metrics = jax.lax.scan(
            epoch, (state.params, state.optimizer_state), jnp.stack(epoch_keys)
        )
        metrics = jax.tree.map(jnp.mean, metrics)
        returns_variance = jnp.var(returns)
        metrics["explained_variance"] = 1.0 - jnp.var(returns - rollout.value) / returns_variance
        action_std = jnp.exp(params.actor["params"]["log_std"])
        metrics["action_std"] = jnp.mean(action_std)
        for index, name in enumerate(ACTION_NAMES):
            metrics[f"action_std/{name}"] = action_std[index]
        return state.replace(params=params, optimizer_state=optimizer_state, key=key), metrics
