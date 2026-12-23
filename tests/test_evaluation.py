"""Tests for the evaluation and the straight-line baseline."""

import csv

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scenario_helpers import make_env, make_scenario

from cf_avoid_rl.baselines.straight_line import straight_line_policy
from cf_avoid_rl.evaluation import (
    OUTCOMES,
    evaluate,
    scenario_table,
    summary_by_obstacles,
    write_csv,
)
from cf_avoid_rl.tasks.scenarios import stack_scenarios


def hover(observation):
    return jnp.zeros((observation.shape[0], 4))


@pytest.fixture(scope="module")
def three_ways_to_end():
    """Hovering in these scenarios reaches the goal, collides and runs out of time."""
    bank = stack_scenarios(
        [
            make_scenario(0, [2.0, 0.0, 1.5], [2.05, 0.0, 1.5]),
            make_scenario(0, [0.0, 0.0, 1.5], [2.0, 0.0, 1.5], sphere=([0.15, 0.0, 1.5], 0.1)),
            make_scenario(0, [0.0, 0.0, 1.5], [2.0, 0.0, 1.5]),
        ]
    )
    env = make_env(bank, 3)
    return env, evaluate(env, hover, jax.random.key(0))


def test_only_the_first_episode_counts(three_ways_to_end):
    env, results = three_ways_to_end
    # The first two restart at once (in random scenarios of the bank); that must not count.
    assert [OUTCOMES[outcome] for outcome in results.outcome] == [
        "reached_goal",
        "collided",
        "timed_out",
    ]
    np.testing.assert_allclose(results.episode_time, [env.dt, env.dt, 10.0], atol=1e-6)
    assert results.trajectory.shape == (env.max_steps, 3, 3)
    assert np.all(np.isnan(results.path_efficiency[1:]))  # only reached goals have one


def test_tables(three_ways_to_end, tmp_path):
    env, results = three_ways_to_end
    rows = scenario_table(results, env.bank)
    assert [row["outcome"] for row in rows] == ["reached_goal", "collided", "timed_out"]
    assert [row["obstacles"] for row in rows] == [0, 1, 0]

    assert all(row["rms_action_change"] == 0.0 for row in rows)  # hovering never changes action

    summary = summary_by_obstacles(rows)
    assert [row["obstacles"] for row in summary] == [0, 1]
    assert summary[0]["reached_goal_rate"] == 0.5 and summary[1]["collided_rate"] == 1.0
    for name in ("mean_yaw_error", "mean_rms_angular_velocity", "mean_rms_action_change"):
        assert name in summary[0]

    write_csv(tmp_path / "episodes.csv", rows)
    with open(tmp_path / "episodes.csv") as file:
        assert len(list(csv.DictReader(file))) == 3


def test_straight_line_reaches_the_goal_in_open_rooms():
    bank = stack_scenarios(
        [
            make_scenario(0, [0.0, 0.0, 1.5], [2.0, 0.0, 1.5], yaw=np.pi / 2),
            make_scenario(0, [-2.0, -1.0, 0.9], [1.8, 1.2, 2.1], velocity=(0.3, -0.3, 0.3)),
        ]
    )
    env = make_env(bank, 2)
    results = evaluate(env, straight_line_policy(env), jax.random.key(0))
    assert all(OUTCOMES[outcome] == "reached_goal" for outcome in results.outcome)
    assert np.all(results.episode_time < 8.0)
    assert np.all((results.path_efficiency > 0.9) & (results.path_efficiency <= 1.0))
