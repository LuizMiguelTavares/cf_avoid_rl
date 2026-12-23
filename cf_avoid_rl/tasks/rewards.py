"""Reward terms, for one environment.

Each term is a function of a `Transition`; the reward YAML picks the terms and their weights, and
the reward is the weighted sum. Adding a term = one function here + one line in the YAML.
Continuous terms are multiplied by the step duration, so their weights are per second and do not
change with the policy rate (docs/design.md, section 6.7).
"""

import jax.numpy as jnp
from flax import struct
from jax import Array


@struct.dataclass
class Transition:
    """What happened in one policy step of one environment."""

    previous_distance_to_goal: Array  # m
    distance_to_goal: Array  # m
    reached_goal: Array  # bool
    crashed: Array  # bool: hit an obstacle or left the arena
    clearance: Array  # m, from the drone's sphere to the nearest obstacle; inf without obstacles
    rotation: Array  # (3, 3) from the body frame to the world frame, after the step
    velocity: Array  # (3,) m/s, world frame, after the step
    angular_velocity: Array  # (3,) rad/s, body frame, after the step
    action: Array  # (4,) the action applied in this step, in [-1, 1]
    previous_action: Array  # (4,) the action of the step before; 0 at the start of an episode
    # Settings the terms need, the same for every environment:
    dt: float = struct.field(pytree_node=False)  # s, duration of one policy step
    proximity_margin: float = struct.field(pytree_node=False)  # m


def yaw_error(rotation: Array, velocity: Array) -> Array:
    """Angle in [0, pi] between the drone's heading and its horizontal direction of flight."""
    heading = jnp.arctan2(rotation[1, 0], rotation[0, 0])  # the body x axis, seen from above
    direction = jnp.arctan2(velocity[1], velocity[0])
    difference = (heading - direction + jnp.pi) % (2 * jnp.pi) - jnp.pi
    return jnp.abs(difference)


def progress(transition: Transition) -> Array:
    """Meters gained toward the goal in this step (negative when moving away)."""
    return transition.previous_distance_to_goal - transition.distance_to_goal


def goal_reached(transition: Transition) -> Array:
    """1 on the step that reaches the goal."""
    return transition.reached_goal.astype(jnp.float32)


def crash(transition: Transition) -> Array:
    """1 on the step that hits an obstacle or leaves the arena (use a negative weight)."""
    return transition.crashed.astype(jnp.float32)


def obstacle_proximity(transition: Transition) -> Array:
    """Per second: 0 beyond the margin, rising linearly to 1 at contact (use a negative weight)."""
    closeness = 1.0 - transition.clearance / transition.proximity_margin
    return jnp.clip(closeness, 0.0, 1.0) * transition.dt


def yaw_alignment(transition: Transition) -> Array:
    """Per second: horizontal speed times exp(-yaw error), as in Song et al. (2023).

    Facing the direction of flight earns the most; hovering earns nothing whatever the yaw.
    """
    horizontal_speed = jnp.linalg.norm(transition.velocity[:2])
    alignment = jnp.exp(-yaw_error(transition.rotation, transition.velocity))
    return horizontal_speed * alignment * transition.dt


def body_rate(transition: Transition) -> Array:
    """Per second: squared angular speed in rad²/s² (use a negative weight)."""
    return jnp.sum(transition.angular_velocity**2) * transition.dt


def action_change(transition: Transition) -> Array:
    """Per second: squared change of the action since the last step (use a negative weight)."""
    return jnp.sum((transition.action - transition.previous_action) ** 2) * transition.dt


REWARD_TERMS = {
    "progress": progress,
    "goal_reached": goal_reached,
    "crash": crash,
    "obstacle_proximity": obstacle_proximity,
    "yaw_alignment": yaw_alignment,
    "body_rate": body_rate,
    "action_change": action_change,
}
