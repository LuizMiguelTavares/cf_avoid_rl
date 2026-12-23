"""Tests for the curriculum on the number of obstacles."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from scenario_helpers import load, make_env, make_scenario

from cf_avoid_rl.config import PPOConfig
from cf_avoid_rl.tasks.scenarios import stack_scenarios
from cf_avoid_rl.training.curriculum import CurriculumSettings, advance, new_progress
from cf_avoid_rl.training.ppo_trainer import PPOTrainer


def run(success_rates, level=0, threshold=0.8, smoothing=0.5, min_iterations=3, max_level=5):
    """Feed one success rate per iteration; return the level after each."""
    progress, level = new_progress(), jnp.array(level)
    levels = []
    for rate in success_rates:
        progress, level = advance(
            progress, level, jnp.array(rate), threshold, smoothing, min_iterations, max_level
        )
        levels.append(int(level))
    return levels


def test_moves_up_once_the_average_reaches_the_threshold():
    # Average with smoothing 0.5: 0.5, 0.75, 0.875 -> up at the third iteration.
    assert run([1.0, 1.0, 1.0, 0.0]) == [0, 0, 1, 1]


def test_waits_for_the_minimum_number_of_iterations():
    # The average passes 0.8 at the third iteration but the minimum is 5.
    assert run([1.0] * 6, min_iterations=5) == [0, 0, 0, 0, 1, 1]


def test_the_average_starts_again_at_every_level():
    # Up at 0.875 (third iteration); the average restarts and needs three iterations again.
    assert run([1.0] * 6, min_iterations=1, smoothing=0.5) == [0, 0, 1, 1, 1, 2]


def test_stops_at_the_last_level():
    assert run([1.0] * 4, level=5, min_iterations=1, smoothing=1.0) == [5, 5, 5, 5]


def test_iterations_without_finished_episodes_change_nothing():
    assert run([1.0, np.nan, 1.0], min_iterations=1, smoothing=0.5, threshold=0.7) == [0, 0, 1]


def test_trainer_moves_each_seed_through_the_levels():
    bank = stack_scenarios(
        [
            make_scenario(0, [-2.0, 0.0, 1.5], [2.0, 0.0, 1.5]),
            make_scenario(1, [-2.0, 0.0, 1.5], [2.0, 0.0, 1.5], sphere=([0.0, 1.0, 1.5], 0.2)),
        ]
    )
    config = dataclasses.replace(
        load("ppo", "default", PPOConfig),
        num_envs=4,
        rollout_steps=8,
        num_minibatches=2,
        update_epochs=1,
        hidden_sizes=[16, 16],
    )
    # A threshold of 0 moves up after the minimum number of iterations, whatever the success.
    settings = CurriculumSettings(threshold=0.0, smoothing=0.5, min_iterations=2)
    trainer = PPOTrainer(make_env(bank, 4), config, settings)
    keys = jax.random.split(jax.random.key(0), 2)
    states = trainer.init_seeds(keys, jax.random.split(jax.random.key(1), 2))

    states, metrics = trainer.train_seeds(states, num_iterations=4)
    # Level 0 during the first two iterations, then level 1, the last one.
    np.testing.assert_array_equal(metrics["level"], [[0, 0, 1, 1], [0, 0, 1, 1]])
    np.testing.assert_array_equal(states.env_state.level, [1, 1])
