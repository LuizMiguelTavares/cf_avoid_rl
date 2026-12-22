"""Ellipsoid obstacles: motion, distance to the drone and collision.

Everything is for one environment; `jax.vmap` runs it for many environments in parallel.
"""

import jax
import jax.numpy as jnp
from flax import struct
from jax import Array

from cf_avoid_rl.geometry import matrix_times_vector

BISECTION_STEPS = 24  # the bracket shrinks 16 million times: far below a millimeter


@struct.dataclass
class Obstacles:
    """The obstacles of one environment, one row per obstacle slot."""

    centers: Array  # (N, 3) in the world frame, m
    semi_axes: Array  # (N, 3), m
    rotations: Array  # (N, 3, 3), from each ellipsoid's frame to the world frame
    velocities: Array  # (N, 3) in the world frame, m/s
    active: Array  # (N,) bool; inactive slots are ignored everywhere


def move_obstacles(obstacles: Obstacles, dt: float) -> Obstacles:
    """Advance every obstacle center by its velocity over `dt` seconds."""
    return obstacles.replace(centers=obstacles.centers + obstacles.velocities * dt)


def distance_to_ellipsoid(point: Array, center: Array, semi_axes: Array, rotation: Array) -> Array:
    """Exact distance from a point to an ellipsoid's surface; 0 if the point is inside.

    With y the point in the ellipsoid's frame and a the semi-axes, the nearest surface point is
    a² y / (t + a²), where t > 0 solves sum((a y / (t + a²))²) = 1. The left side decreases with t,
    so t is found by bisection (Eberly, "Distance from a point to an ellipse, an ellipsoid, or a
    hyperellipsoid", 2013).
    """
    y = jnp.stack(matrix_times_vector(rotation.T, point - center))
    a_squared = semi_axes**2

    def surface_equation(t):
        return jnp.sum((semi_axes * y / (t + a_squared)) ** 2) - 1.0

    def bisection_step(_, bounds):
        low, high = bounds
        middle = 0.5 * (low + high)
        root_is_above = surface_equation(middle) > 0.0
        return jnp.where(root_is_above, middle, low), jnp.where(root_is_above, high, middle)

    # At t = max(a) * |y| every term is at most y_i² / |y|², so the root lies in [0, high].
    high = jnp.max(semi_axes) * jnp.linalg.norm(y)
    low, high = jax.lax.fori_loop(0, BISECTION_STEPS, bisection_step, (0.0, high))
    t = 0.5 * (low + high)
    nearest_point = a_squared * y / (t + a_squared)

    outside = jnp.sum((y / semi_axes) ** 2) > 1.0
    return jnp.where(outside, jnp.linalg.norm(y - nearest_point), 0.0)


def clearance(position: Array, obstacles: Obstacles, drone_radius: float) -> Array:
    """Distance from the drone's collision sphere to the nearest active obstacle; inf if none."""
    distances = jax.vmap(distance_to_ellipsoid, in_axes=(None, 0, 0, 0))(
        position, obstacles.centers, obstacles.semi_axes, obstacles.rotations
    )
    distances = jnp.where(obstacles.active, distances, jnp.inf)
    return jnp.min(distances) - drone_radius


def collides(position: Array, obstacles: Obstacles, drone_radius: float) -> Array:
    """Whether the drone's collision sphere touches or enters an active obstacle."""
    return clearance(position, obstacles, drone_radius) <= 0.0
