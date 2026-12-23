"""Tests for the PPO agent and trainer."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scenario_helpers import load, make_env, make_scenario

from cf_avoid_rl.agents.ppo import (
    PPO,
    gaussian_log_prob,
    new_normalizer,
    normalize,
    update_normalizer,
)
from cf_avoid_rl.config import PPOConfig
from cf_avoid_rl.tasks.scenarios import stack_scenarios
from cf_avoid_rl.training.ppo_trainer import ACTION_NAMES, PPOTrainer, Rollout, compute_gae


def test_gae_by_hand():
    """Three environments over three steps, with gamma = lambda = 0.5, rewards 1 and values 0.

    Environment 0 never ends: deltas 1, 1, 1 + 0.5 * 2 (bootstrap value 2) = 2, so the advantages
    are 2, then 1 + 0.25 * 2 = 1.5, then 1 + 0.25 * 1.5 = 1.375 (from the last step back).
    Environment 1 terminates at step 1: no future value there and no sum across it, so step 1 keeps
    its delta, 1, and step 0 gets 1 + 0.25 * 1 = 1.25.
    Environment 2 is truncated at step 1: that step gets 0 and step 0 keeps its own delta, 1.
    """
    shape = (3, 3)  # (steps, environments)
    rollout = Rollout(
        observation=jnp.zeros(shape + (1,)),
        action=jnp.zeros(shape + (4,)),
        log_prob=jnp.zeros(shape),
        value=jnp.zeros(shape),
        reward=jnp.ones(shape),
        terminated=jnp.zeros(shape).at[1, 1].set(1.0),
        truncated=jnp.zeros(shape).at[1, 2].set(1.0),
    )
    advantage, returns = compute_gae(rollout, jnp.full(3, 2.0), gamma=0.5, gae_lambda=0.5)
    expected = np.array([[1.375, 1.25, 1.0], [1.5, 1.0, 0.0], [2.0, 2.0, 2.0]])
    np.testing.assert_allclose(advantage, expected)
    np.testing.assert_allclose(returns, expected)  # values are 0


def test_normalizer_matches_the_statistics_of_all_batches():
    rng = np.random.default_rng(0)
    batches = [rng.normal(loc=3.0, scale=2.0, size=(50, 4)) for _ in range(5)]
    normalizer = new_normalizer(4)
    for batch in batches:
        normalizer = update_normalizer(normalizer, jnp.asarray(batch))
    everything = np.concatenate(batches)
    np.testing.assert_allclose(normalizer.mean, everything.mean(axis=0), rtol=1e-4)
    np.testing.assert_allclose(normalizer.variance, everything.var(axis=0), rtol=1e-3)
    normalized = normalize(normalizer, jnp.asarray(everything))
    np.testing.assert_allclose(normalized.mean(axis=0), 0.0, atol=1e-3)
    np.testing.assert_allclose(normalized.std(axis=0), 1.0, atol=1e-3)


def test_gaussian_log_prob():
    mean, log_std = jnp.array([0.1, -0.2]), jnp.array([-0.5, 0.3])
    action = jnp.array([0.4, 0.0])
    expected = jnp.sum(jax.scipy.stats.norm.logpdf(action, mean, jnp.exp(log_std)))
    np.testing.assert_allclose(gaussian_log_prob(mean, log_std, action), expected, rtol=1e-6)


def test_approximate_kl_stays_finite_when_a_sample_becomes_very_unlikely():
    """A log ratio of -200 makes the ratio round to 0 in float32; the KL must still be finite.

    (r - 1) - log r with log r = -200 is -1 + 200 = 199.
    """
    config = dataclasses.replace(load("ppo", "default", PPOConfig), hidden_sizes=[8])
    agent = PPO(observation_size=3, action_size=4, config=config)
    params = agent.init(jax.random.key(0))
    observation, action = jnp.zeros((2, 3)), jnp.zeros((2, 4))
    mean, log_std = agent.actor.apply(params.actor, observation)
    log_prob = gaussian_log_prob(mean, log_std, action)
    batch = {
        "observation": observation,
        "action": action,
        "log_prob": log_prob + jnp.array([0.0, 200.0]),  # log ratios 0 and -200
        "advantage": jnp.zeros(2),
        "return": jnp.zeros(2),
        "keep": jnp.ones(2),
    }
    _, metrics = agent.loss(params, batch)
    np.testing.assert_allclose(metrics["approximate_kl"], (0.0 + 199.0) / 2, rtol=1e-5)


@pytest.fixture(scope="module")
def trainer() -> PPOTrainer:
    bank = stack_scenarios([make_scenario(0, [-2.0, 0.0, 1.5], [2.0, 0.0, 1.5])])
    config = dataclasses.replace(
        load("ppo", "default", PPOConfig),
        num_envs=4,
        rollout_steps=8,
        num_minibatches=2,
        update_epochs=2,
        hidden_sizes=[32, 32],
    )
    return PPOTrainer(make_env(bank, 4), config)


def test_the_untrained_policy_stays_close_to_hover(trainer):
    state = trainer.init(jax.random.key(0), jax.random.key(1))
    policy = trainer.agent.deterministic_policy(state.params, state.normalizer)
    assert np.all(np.abs(policy(state.observation)) < 0.05)


def test_training_iterations_run_and_repeat(trainer):
    first, metrics = trainer.train(
        trainer.init(jax.random.key(0), jax.random.key(1)), num_iterations=3
    )
    second, _ = trainer.train(trainer.init(jax.random.key(0), jax.random.key(1)), num_iterations=3)

    assert int(first.iteration) == 3
    for name in ("policy_loss", "value_loss", "approximate_kl", "reward"):
        assert np.all(np.isfinite(metrics[name])), name
    start = trainer.init(jax.random.key(0), jax.random.key(1)).params
    changed = jax.tree.map(lambda a, b: not np.allclose(a, b), start, first.params)
    assert any(jax.tree.leaves(changed))
    jax.tree.map(np.testing.assert_array_equal, first.params, second.params)


def test_training_logs_the_std_of_every_action_entry(trainer):
    state, metrics = trainer.train(
        trainer.init(jax.random.key(0), jax.random.key(1)), num_iterations=1
    )
    action_std = np.exp(state.params.actor["params"]["log_std"])
    for index, name in enumerate(ACTION_NAMES):
        np.testing.assert_allclose(metrics[f"action_std/{name}"][-1], action_std[index], rtol=1e-6)
    np.testing.assert_allclose(metrics["action_std"][-1], action_std.mean(), rtol=1e-6)
