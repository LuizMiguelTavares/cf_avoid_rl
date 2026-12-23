"""PPO agent: actor and critic networks, observation normalization and the PPO loss.

Actor and critic are separate tanh MLPs. The actor's mean goes through a tanh, so it lies in
[-1, 1]; its standard deviation is a learned parameter that does not depend on the observation.
These choices follow Andrychowicz et al. (2021) and the PPO of crazyflow_experiments (MIT license,
LearnSysLab).
"""

from collections.abc import Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from jax import Array

from cf_avoid_rl.config import PPOConfig


class Actor(nn.Module):
    hidden_sizes: tuple[int, ...]
    action_size: int
    initial_log_std: float

    @nn.compact
    def __call__(self, observation: Array) -> tuple[Array, Array]:
        """Mean in [-1, 1] and log standard deviation of the action distribution."""
        x = observation
        for size in self.hidden_sizes:
            x = nn.tanh(nn.Dense(size, kernel_init=nn.initializers.orthogonal(np.sqrt(2)))(x))
        # A small last layer: the first actions stay close to zero (hover).
        mean = nn.tanh(nn.Dense(self.action_size, kernel_init=nn.initializers.orthogonal(0.01))(x))
        log_std = self.param(
            "log_std", nn.initializers.constant(self.initial_log_std), (self.action_size,)
        )
        return mean, log_std


class Critic(nn.Module):
    hidden_sizes: tuple[int, ...]

    @nn.compact
    def __call__(self, observation: Array) -> Array:
        """Estimated return from this observation."""
        x = observation
        for size in self.hidden_sizes:
            x = nn.tanh(nn.Dense(size, kernel_init=nn.initializers.orthogonal(np.sqrt(2)))(x))
        return nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(x)[..., 0]


@struct.dataclass
class AgentParams:
    actor: dict
    critic: dict


@struct.dataclass
class ObservationNormalizer:
    """Running mean and variance of every observation entry, over all observations seen."""

    count: Array
    mean: Array
    variance: Array


def new_normalizer(size: int) -> ObservationNormalizer:
    return ObservationNormalizer(
        count=jnp.array(1e-4), mean=jnp.zeros(size), variance=jnp.ones(size)
    )


def update_normalizer(normalizer: ObservationNormalizer, batch: Array) -> ObservationNormalizer:
    """Add a batch of observations (rows) to the running statistics (Chan et al.'s formula)."""
    batch_count = batch.shape[0]
    batch_mean, batch_variance = jnp.mean(batch, axis=0), jnp.var(batch, axis=0)
    total = normalizer.count + batch_count
    delta = batch_mean - normalizer.mean
    squares = (
        normalizer.variance * normalizer.count
        + batch_variance * batch_count
        + delta**2 * normalizer.count * batch_count / total
    )
    return ObservationNormalizer(
        count=total, mean=normalizer.mean + delta * batch_count / total, variance=squares / total
    )


def normalize(normalizer: ObservationNormalizer, observation: Array) -> Array:
    """Zero mean and unit variance per entry, clipped to ±10."""
    scaled = (observation - normalizer.mean) / jnp.sqrt(normalizer.variance + 1e-8)
    return jnp.clip(scaled, -10.0, 10.0)


def gaussian_log_prob(mean: Array, log_std: Array, action: Array) -> Array:
    """Log density of the action under independent normal distributions, summed over entries."""
    z = (action - mean) / jnp.exp(log_std)
    return jnp.sum(-0.5 * z**2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


class PPO:
    """Networks and losses of the agent; the parameters live outside, in `AgentParams`."""

    def __init__(self, observation_size: int, action_size: int, config: PPOConfig):
        hidden_sizes = tuple(config.hidden_sizes)
        self.actor = Actor(hidden_sizes, action_size, float(np.log(config.initial_action_std)))
        self.critic = Critic(hidden_sizes)
        self.observation_size = observation_size
        self.config = config
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_gradient_norm),
            optax.adam(config.learning_rate, eps=1e-5),
        )

    def init(self, key: Array) -> AgentParams:
        actor_key, critic_key = jax.random.split(key)
        dummy = jnp.zeros((1, self.observation_size))
        return AgentParams(
            actor=self.actor.init(actor_key, dummy), critic=self.critic.init(critic_key, dummy)
        )

    def sample_action(self, params: AgentParams, observation: Array, key: Array) -> tuple:
        """Random action from the policy, its log probability and the critic's value."""
        mean, log_std = self.actor.apply(params.actor, observation)
        action = mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)
        value = self.critic.apply(params.critic, observation)
        return action, gaussian_log_prob(mean, log_std, action), value

    def value(self, params: AgentParams, observation: Array) -> Array:
        return self.critic.apply(params.critic, observation)

    def loss(self, params: AgentParams, batch: dict) -> tuple[Array, dict]:
        """PPO loss of a minibatch; steps with `keep` = 0 (truncated) do not count.

        The batch holds normalized observations, actions, their old log probabilities, advantages
        (already normalized), returns and `keep`.
        """
        keep = batch["keep"]

        def average(values: Array) -> Array:
            return jnp.sum(values * keep) / jnp.maximum(jnp.sum(keep), 1.0)

        mean, log_std = self.actor.apply(params.actor, batch["observation"])
        log_prob = gaussian_log_prob(mean, log_std, batch["action"])
        log_ratio = log_prob - batch["log_prob"]
        ratio = jnp.exp(log_ratio)
        clipped = jnp.clip(ratio, 1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio)
        advantage = batch["advantage"]
        policy_loss = -average(jnp.minimum(ratio * advantage, clipped * advantage))

        value = self.critic.apply(params.critic, batch["observation"])
        value_loss = 0.5 * average((value - batch["return"]) ** 2)
        entropy = jnp.sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e))

        loss = (
            policy_loss
            + self.config.value_coefficient * value_loss
            - self.config.entropy_coefficient * entropy
        )
        metrics = {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            # (ratio - 1) - log(ratio), written with the log ratio: a tiny ratio rounds to 0 in
            # float32 and its log would be infinite (Schulman, "Approximating KL Divergence").
            "approximate_kl": average(jnp.expm1(log_ratio) - log_ratio),
            "clipped_fraction": average((jnp.abs(ratio - 1.0) > self.config.clip_ratio) * 1.0),
        }
        return loss, metrics

    def deterministic_policy(
        self, params: AgentParams, normalizer: ObservationNormalizer
    ) -> Callable[[Array], Array]:
        """The mean action as a policy (observations -> actions), for evaluation and export."""

        def policy(observation: Array) -> Array:
            return self.actor.apply(params.actor, normalize(normalizer, observation))[0]

        return policy
