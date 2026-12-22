"""When an episode ends, for one environment.

Reaching the goal, colliding and leaving the arena end the episode (terminations). Running out of
time is a truncation, handled by the environment: the episode is cut, not finished.
"""

import jax.numpy as jnp
from jax import Array


def reached_goal(position: Array, goal: Array, success_radius: float) -> Array:
    """The drone center is inside the success sphere around the goal."""
    return jnp.linalg.norm(goal - position) <= success_radius


def collided(clearance: Array) -> Array:
    """The drone's sphere touches an obstacle (the rule of tasks/obstacles.collides)."""
    return clearance <= 0.0


def left_arena(position: Array, box_min: Array, box_max: Array) -> Array:
    """The drone center is outside the arena's virtual walls, floor or ceiling."""
    return jnp.any(position < box_min) | jnp.any(position > box_max)
