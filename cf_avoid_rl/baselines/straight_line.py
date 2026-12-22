"""Fly straight to the goal and ignore the obstacles.

A baseline, and a check of the environment: its success rate per level should be close to the
share of scenarios whose straight line is free (stored in the scenario bank).

Like any policy here, it maps observations to actions, so it is evaluated exactly like the learned
policies. Everything it needs is in the observation, in the body frame: the vector to the goal, the
velocity and the rotation matrix (which gives the direction of gravity).
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from cf_avoid_rl.envs.obstacle_avoidance_env import ObstacleAvoidanceEnv


@dataclass(frozen=True)
class StraightLineGains:
    max_speed: float = 1.0  # m/s
    position_gain: float = 1.0  # 1/s: desired speed = gain * distance, up to max_speed
    velocity_gain: float = 2.0  # 1/s: desired acceleration = gain * velocity error
    attitude_gain: float = 8.0  # 1/s: body rate = gain * tilt error


def straight_line_policy(
    env: ObstacleAvoidanceEnv, gains: StraightLineGains = StraightLineGains()
) -> Callable[[Array], Array]:
    """A policy (observations of all environments -> actions) that flies straight to the goal."""
    layout = env.observation_layout
    drone = env.drone_env

    def act(observation: Array) -> Array:
        to_goal = observation[layout["goal_vector"]]
        velocity = observation[layout["velocity"]]
        rotation = observation[layout["rotation_matrix"]].reshape(3, 3)
        up = rotation[2]  # the world's vertical, seen in the body frame

        distance = jnp.linalg.norm(to_goal)
        speed = jnp.minimum(gains.max_speed, gains.position_gain * distance)
        desired_velocity = speed * to_goal / jnp.maximum(distance, 1e-6)
        # Acceleration the thrust must give: track the velocity and hold against gravity.
        desired = gains.velocity_gain * (desired_velocity - velocity) + drone.gravity * up

        # Thrust along the body z axis; tilt the body z axis toward the desired acceleration.
        direction = desired / jnp.linalg.norm(desired)
        tilt_error = jnp.array([-direction[1], direction[0], 0.0])  # z axis × direction
        body_rates = gains.attitude_gain * tilt_error  # no yaw rate: the yaw is left as it is
        return drone.action_from_commands(body_rates, desired[2])

    return jax.vmap(act)
