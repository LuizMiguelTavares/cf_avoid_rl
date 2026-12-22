"""Tests for the Crazyflie environment in Crazyflow."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cf_avoid_rl.config import DroneConfig
from cf_avoid_rl.envs.drone_env import DroneEnv

DRONE = DroneConfig(
    crazyflow_model="cf21B_500",
    collision_radius=0.1,
    max_roll_pitch_rate=3.0,
    max_yaw_rate=1.5,
    min_collective_acceleration=8.0,
    max_collective_acceleration=18.0,
    attitude_leveling=False,
)
NUM_ENVS = 3


def hovering_data(env: DroneEnv):
    """All environments level and still at 1.5 m."""
    return env.reset(
        env.initial_data(),
        jnp.ones(env.num_envs, dtype=bool),
        jnp.tile(jnp.array([0.0, 0.0, 1.5]), (env.num_envs, 1)),
        jnp.tile(jnp.eye(3), (env.num_envs, 1, 1)),
        jnp.zeros((env.num_envs, 3)),
        jnp.zeros((env.num_envs, 3)),
    )


def rollout(env: DroneEnv, data, actions, steps: int):
    """Same actions at every step; returns the drone states at every step."""

    @jax.jit
    def run(data):
        def body(data, _):
            data = env.step(data, actions)
            return data, env.drone_state(data)

        return jax.lax.scan(body, data, None, length=steps)[1]

    return run(data)


@pytest.fixture(scope="module")
def env() -> DroneEnv:
    return DroneEnv(DRONE, NUM_ENVS, device="cpu")


def test_scale_action(env):
    hover_thrust = env.mass * env.gravity
    commands = env.scale_action(
        jnp.array([[0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 1.0, 1.0], [0.5, 0.0, -0.5, -1.0]])
    )
    np.testing.assert_allclose(commands[0], [0.0, 0.0, 0.0, hover_thrust], rtol=1e-6)
    np.testing.assert_allclose(commands[1], [3.0, -3.0, 1.5, env.mass * 18.0], rtol=1e-6)
    np.testing.assert_allclose(commands[2], [1.5, 0.0, -0.75, env.mass * 8.0], rtol=1e-6)
    np.testing.assert_allclose(env.scale_action(jnp.full(4, 7.0)), env.scale_action(jnp.ones(4)))


def test_action_from_commands_inverts_scale_action(env):
    actions = jax.random.uniform(jax.random.key(0), (50, 4), minval=-1.0, maxval=1.0)
    commands = env.scale_action(actions)
    acceleration = commands[:, 3] / env.mass
    np.testing.assert_allclose(
        env.action_from_commands(commands[:, :3], acceleration), actions, atol=1e-5
    )


def test_reset_sets_the_masked_environments(env):
    rotation = jnp.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90° yaw
    data = env.reset(
        hovering_data(env),
        jnp.array([False, True, False]),
        jnp.tile(jnp.array([1.0, -1.0, 2.0]), (NUM_ENVS, 1)),
        jnp.tile(rotation, (NUM_ENVS, 1, 1)),
        jnp.tile(jnp.array([0.1, 0.2, 0.3]), (NUM_ENVS, 1)),
        jnp.tile(jnp.array([0.4, 0.5, 0.6]), (NUM_ENVS, 1)),
    )
    position, rotations, velocity, angular_velocity = env.drone_state(data)

    np.testing.assert_allclose(position[1], [1.0, -1.0, 2.0])
    np.testing.assert_allclose(rotations[1], rotation, atol=1e-6)
    np.testing.assert_allclose(velocity[1], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(angular_velocity[1], [0.4, 0.5, 0.6])
    np.testing.assert_allclose(data.states.rotor_vel[1], env.hover_rotor_velocity)
    # Environments outside the mask keep their state.
    np.testing.assert_allclose(np.asarray(position)[[0, 2]], [[0.0, 0.0, 1.5]] * 2)


def test_zero_action_hovers(env):
    position, _, velocity, _ = rollout(env, hovering_data(env), jnp.zeros((NUM_ENVS, 4)), 100)
    np.testing.assert_allclose(position[-1], [[0.0, 0.0, 1.5]] * NUM_ENVS, atol=1e-3)
    np.testing.assert_allclose(velocity[-1], 0.0, atol=1e-3)


def test_yaw_rate_is_tracked(env):
    actions = jnp.tile(jnp.array([0.0, 0.0, 0.5, 0.0]), (NUM_ENVS, 1))  # 0.75 rad/s
    _, _, _, angular_velocity = rollout(env, hovering_data(env), actions, 50)
    np.testing.assert_allclose(angular_velocity[-1, :, 2], 0.75, atol=0.01)


def test_roll_rate_is_tracked(env):
    actions = jnp.tile(jnp.array([0.3, 0.0, 0.0, 0.0]), (NUM_ENVS, 1))  # 0.9 rad/s
    _, _, _, angular_velocity = rollout(env, hovering_data(env), actions, 50)
    np.testing.assert_allclose(angular_velocity[-1, :, 0], 0.9, atol=0.02)


def test_attitude_leveling_stops_a_steady_roll():
    leveling_env = DroneEnv(dataclasses.replace(DRONE, attitude_leveling=True), 1, device="cpu")
    actions = jnp.array([[0.3, 0.0, 0.0, 0.0]])
    _, _, _, angular_velocity = rollout(leveling_env, hovering_data(leveling_env), actions, 50)
    assert abs(angular_velocity[-1, 0, 0]) < 0.1


def test_same_actions_give_the_same_flight(env):
    actions = jax.random.uniform(jax.random.key(0), (NUM_ENVS, 4), minval=-0.3, maxval=0.3)
    first = rollout(env, hovering_data(env), actions, 30)
    second = rollout(env, hovering_data(env), actions, 30)
    jax.tree.map(np.testing.assert_array_equal, first, second)


@pytest.mark.skipif(not any(device.platform == "gpu" for device in jax.devices()), reason="no GPU")
def test_cpu_and_gpu_agree(env):
    """Guards against the reduced float32 precision JAX uses on recent NVIDIA GPUs."""
    actions = jax.random.uniform(jax.random.key(1), (NUM_ENVS, 4), minval=-0.3, maxval=0.3)
    gpu_env = DroneEnv(DRONE, NUM_ENVS, device="gpu")
    on_cpu = rollout(env, hovering_data(env), actions, 100)
    on_gpu = rollout(
        gpu_env, hovering_data(gpu_env), jax.device_put(actions, jax.devices("gpu")[0]), 100
    )
    position_cpu, position_gpu = np.asarray(on_cpu[0]), np.asarray(on_gpu[0])
    np.testing.assert_allclose(position_gpu, position_cpu, atol=1e-5)
