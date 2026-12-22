"""Reward terms, for one environment.

Each term is a function of a `Transition`; the reward YAML picks the terms and their weights, and
the reward is the weighted sum. Adding a term = one function here + one line in the YAML.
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


def progress(transition: Transition) -> Array:
    """Meters gained toward the goal in this step (negative when moving away)."""
    return transition.previous_distance_to_goal - transition.distance_to_goal


def goal_reached(transition: Transition) -> Array:
    """1 on the step that reaches the goal."""
    return transition.reached_goal.astype(jnp.float32)


def crash(transition: Transition) -> Array:
    """1 on the step that hits an obstacle or leaves the arena (use a negative weight)."""
    return transition.crashed.astype(jnp.float32)


REWARD_TERMS = {
    "progress": progress,
    "goal_reached": goal_reached,
    "crash": crash,
}
