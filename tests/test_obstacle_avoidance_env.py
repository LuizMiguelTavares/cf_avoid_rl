"""Tests for the obstacle avoidance environment.

The test bank holds one hand-made scenario per level, so resetting at a level picks a situation.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from cf_avoid_rl.config import ArenaConfig, DroneConfig, RewardConfig, SensorConfig, TaskConfig
from cf_avoid_rl.envs.obstacle_avoidance_env import ObstacleAvoidanceEnv
from cf_avoid_rl.tasks.obstacles import Obstacles
from cf_avoid_rl.tasks.scenarios import Scenario, rotation_from_euler, stack_scenarios

CONFIGS = Path(__file__).parents[1] / "configs"
MAX_OBSTACLES = 10
NUM_ENVS = 2
HOVER = jnp.zeros((NUM_ENVS, 4))

OPEN_ROOM, NEAR_GOAL, INSIDE_OBSTACLE, NEAR_FLOOR, MOVING_TO_GOAL = range(5)


def load(group: str, name: str, schema):
    """A configuration file, checked against its dataclass."""
    file = OmegaConf.load(CONFIGS / group / f"{name}.yaml")
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(schema), file))


def make_scenario(level, start, goal, yaw=0.0, velocity=(0.0, 0.0, 0.0), sphere=None) -> Scenario:
    """A hand-made scenario, with at most one spherical obstacle (center, radius)."""
    centers, semi_axes = np.full((MAX_OBSTACLES, 3), 1000.0), np.ones((MAX_OBSTACLES, 3))
    active = np.zeros(MAX_OBSTACLES, dtype=bool)
    if sphere is not None:
        centers[0], semi_axes[0], active[0] = sphere[0], sphere[1], True
    start, goal = np.array(start, dtype=float), np.array(goal, dtype=float)
    return Scenario(
        level=np.int32(level),
        start_position=start,
        start_rotation=rotation_from_euler(0.0, 0.0, yaw),
        start_velocity=np.array(velocity, dtype=float),
        start_angular_velocity=np.zeros(3),
        goal=goal,
        obstacles=Obstacles(
            centers=centers,
            semi_axes=semi_axes,
            rotations=np.tile(np.eye(3), (MAX_OBSTACLES, 1, 1)),
            velocities=np.zeros((MAX_OBSTACLES, 3)),
            active=active,
        ),
        shortest_path_length=np.linalg.norm(goal - start),
        straight_line_blocked=False,
        tortuosity=1.0,
        narrowest_passage=np.inf,
        angle_over_length=0.0,
    )


@pytest.fixture(scope="module")
def env() -> ObstacleAvoidanceEnv:
    bank = stack_scenarios(
        [
            make_scenario(OPEN_ROOM, [0.0, 0.0, 1.5], [2.0, 0.0, 1.5], yaw=np.pi / 2),
            make_scenario(NEAR_GOAL, [2.0, 0.0, 1.5], [2.05, 0.0, 1.5]),
            make_scenario(
                INSIDE_OBSTACLE, [0.0, 0.0, 1.5], [2.0, 0.0, 1.5], sphere=([0.15, 0.0, 1.5], 0.1)
            ),
            make_scenario(NEAR_FLOOR, [0.0, 0.0, 0.52], [2.0, 0.0, 1.5]),
            make_scenario(MOVING_TO_GOAL, [0.0, 0.0, 1.5], [2.0, 0.0, 1.5], velocity=(1.0, 0, 0)),
        ]
    )
    return ObstacleAvoidanceEnv(
        load("drone", "cf21B_500", DroneConfig),
        load("arena", "lab", ArenaConfig),
        load("sensor", "omni", SensorConfig),
        load("task", "obstacle_avoidance", TaskConfig),
        load("reward", "first_training", RewardConfig),
        bank,
        NUM_ENVS,
        device="cpu",
    )


@pytest.fixture(scope="module")
def reset(env):
    return jax.jit(env.reset)


@pytest.fixture(scope="module")
def step(env):
    return jax.jit(env.step)


def test_observation_layout_and_frames(env, reset):
    _, observation = reset(jax.random.key(0), OPEN_ROOM)
    assert observation.shape == (NUM_ENVS, 3 + 3 + 9 + 3 + 256 + 4)
    first = np.asarray(observation[0])
    # The drone faces +y (yaw 90°): the goal, 2 m along +x, is on its right (body -y).
    np.testing.assert_allclose(first[0:3], [0.0, -2.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(first[3:6], 0.0, atol=1e-6)  # still
    np.testing.assert_allclose(first[6:15], rotation_from_euler(0, 0, np.pi / 2).ravel(), atol=1e-6)
    rays = first[18:274]
    assert np.all((rays >= 0.0) & (rays <= 1.0)) and np.any(rays < 1.0)  # walls within 3 m
    np.testing.assert_allclose(first[274:], 0.0)  # no previous action yet


def test_reaching_the_goal(env, reset, step):
    state, _ = reset(jax.random.key(0), NEAR_GOAL)
    state, _, reward, terminated, truncated, info = step(state, HOVER)
    assert np.all(info["reached_goal"]) and np.all(terminated) and not np.any(truncated)
    np.testing.assert_allclose(info["reward_terms"]["goal_reached"], 10.0)
    np.testing.assert_allclose(reward, info["reward_terms"]["goal_reached"], atol=0.01)
    np.testing.assert_array_equal(state.steps, 0)  # restarted


def test_collision(env, reset, step):
    state, _ = reset(jax.random.key(0), INSIDE_OBSTACLE)
    _, _, _, terminated, _, info = step(state, HOVER)
    assert np.all(info["collided"]) and np.all(terminated)
    np.testing.assert_allclose(info["reward_terms"]["crash"], -10.0)


def test_leaving_the_arena(env, reset, step):
    state, _ = reset(jax.random.key(0), NEAR_FLOOR)
    fall = jnp.tile(jnp.array([0.0, 0.0, 0.0, -1.0]), (NUM_ENVS, 1))
    for _ in range(30):
        state, _, _, terminated, _, info = step(state, fall)
        if np.all(terminated):
            break
    assert np.all(info["left_arena"]) and not np.any(info["collided"])
    np.testing.assert_allclose(info["reward_terms"]["crash"], -10.0)


def test_only_finished_episodes_restart(env, reset, step):
    state, _ = reset(jax.random.key(0), NEAR_FLOOR)
    actions = jnp.array([[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0]])  # one falls, one hovers
    for count in range(1, 31):
        state, _, _, terminated, _, _ = step(state, actions)
        if terminated[0]:
            break
    assert terminated[0] and not terminated[1]
    np.testing.assert_array_equal(state.steps, [0, count])
    np.testing.assert_allclose(env.drone_env.drone_state(state.drone)[0][0], [0.0, 0.0, 0.52])


def test_progress_reward(env, reset, step):
    state, _ = reset(jax.random.key(0), MOVING_TO_GOAL)
    _, _, _, _, _, info = step(state, HOVER)
    # 1 m/s toward the goal for 0.01 s: about 1 cm of progress.
    np.testing.assert_allclose(info["reward_terms"]["progress"], 0.01, atol=0.001)


def test_truncation_restarts_without_terminating(env, reset):
    nudge = jnp.tile(jnp.array([0.0, 0.0, 0.01, 0.0]), (NUM_ENVS, 1))  # slow yaw, no climb

    @jax.jit
    def fly(state):
        def body(state, _):
            state, observation, _, terminated, truncated, _ = env.step(state, nudge)
            return state, (observation, terminated, truncated)

        return jax.lax.scan(body, state, None, length=env.max_steps)

    state, _ = reset(jax.random.key(0), OPEN_ROOM)
    state, (observations, terminated, truncated) = fly(state)
    assert not np.any(terminated)
    assert np.all(truncated[-1]) and not np.any(truncated[:-1])
    # Until the cut, the observation holds the last action; the new episode starts without one.
    np.testing.assert_allclose(observations[-2][:, -4:], nudge, atol=1e-6)
    np.testing.assert_allclose(observations[-1][:, -4:], 0.0)
    np.testing.assert_array_equal(state.steps, 0)


def test_random_flight_in_a_scan(env, reset):
    @jax.jit
    def fly(state, key):
        def body(carry, _):
            state, key = carry
            key, action_key = jax.random.split(key)
            action = jax.random.uniform(action_key, (NUM_ENVS, 4), minval=-1.0, maxval=1.0)
            state, observation, reward, _, _, _ = env.step(state, action)
            return (state, key), (observation, reward)

        return jax.lax.scan(body, (state, key), None, length=200)

    state, _ = reset(jax.random.key(1), OPEN_ROOM)
    _, (observations, rewards) = fly(state, jax.random.key(2))
    assert observations.shape == (200, NUM_ENVS, 278)
    assert np.all(np.isfinite(observations)) and np.all(np.isfinite(rewards))


def test_bank_must_be_in_level_order():
    shuffled = stack_scenarios(
        [
            make_scenario(1, [0.0, 0.0, 1.5], [2.0, 0.0, 1.5]),
            make_scenario(0, [0.0, 0.0, 1.5], [2.0, 0.0, 1.5]),
        ]
    )
    with pytest.raises(ValueError, match="level order"):
        ObstacleAvoidanceEnv(
            load("drone", "cf21B_500", DroneConfig),
            load("arena", "lab", ArenaConfig),
            load("sensor", "omni", SensorConfig),
            load("task", "obstacle_avoidance", TaskConfig),
            load("reward", "first_training", RewardConfig),
            shuffled,
            NUM_ENVS,
        )
