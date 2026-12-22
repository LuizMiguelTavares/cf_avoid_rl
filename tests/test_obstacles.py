"""Tests for the ellipsoid obstacles."""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from cf_avoid_rl.tasks.obstacles import (
    Obstacles,
    clearance,
    collides,
    distance_to_ellipsoid,
    move_obstacles,
)

DRONE_RADIUS = 0.1
distance_to_ellipsoid_compiled = jax.jit(distance_to_ellipsoid)


def rotation_about_z(angle: float) -> jax.Array:
    cos, sin = np.cos(angle), np.sin(angle)
    return jnp.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def make_obstacles(centers, semi_axes, active=None, velocities=None) -> Obstacles:
    """Axis-aligned obstacles, all active and still unless told otherwise."""
    centers = jnp.asarray(centers, dtype=float)
    count = len(centers)
    return Obstacles(
        centers=centers,
        semi_axes=jnp.asarray(semi_axes, dtype=float),
        rotations=jnp.broadcast_to(jnp.eye(3), (count, 3, 3)),
        velocities=jnp.zeros((count, 3)) if velocities is None else jnp.asarray(velocities),
        active=jnp.ones(count, dtype=bool) if active is None else jnp.asarray(active),
    )


def distance(point, center, semi_axes, rotation=None) -> float:
    rotation = jnp.eye(3) if rotation is None else rotation
    return float(
        distance_to_ellipsoid_compiled(
            jnp.asarray(point, dtype=float),
            jnp.asarray(center, dtype=float),
            jnp.asarray(semi_axes, dtype=float),
            rotation,
        )
    )


def test_distance_along_the_axes():
    sphere = ([2.0, 0.0, 0.0], [0.5, 0.5, 0.5])
    np.testing.assert_allclose(distance([0.0, 0.0, 0.0], *sphere), 1.5, atol=1e-6)

    # The 1 m semi-axis is turned from x to y.
    turned = rotation_about_z(np.pi / 2)
    long_and_thin = ([0.0, 0.0, 0.0], [1.0, 0.2, 0.2])
    np.testing.assert_allclose(distance([2.0, 0.0, 0.0], *long_and_thin, turned), 1.8, atol=1e-6)
    np.testing.assert_allclose(distance([0.0, 3.0, 0.0], *long_and_thin, turned), 2.0, atol=1e-6)

    flat_disk = ([0.0, 0.0, 0.0], [1.0, 1.0, 0.1])
    np.testing.assert_allclose(distance([0.0, 0.0, 0.5], *flat_disk), 0.4, atol=1e-6)
    np.testing.assert_allclose(distance([2.0, 0.0, 0.0], *flat_disk), 1.0, atol=1e-6)

    # Beside a pole, 0.3 m above its center, where its radius is 0.1 * sqrt(1 - 0.03²).
    pole = ([0.0, 0.0, 1.5], [0.1, 0.1, 10.0])
    expected = 1.0 - 0.1 * np.sqrt(1.0 - 0.03**2)
    np.testing.assert_allclose(distance([1.0, 0.0, 1.8], *pole), expected, atol=1e-5)


def test_distance_matches_brute_force():
    """Compare with the nearest of 400 000 points sampled on each ellipsoid's surface."""
    rng = np.random.default_rng(0)
    num_samples = 400_000
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    index = np.arange(num_samples) + 0.5
    height = 1.0 - 2.0 * index / num_samples
    ring = np.sqrt(1.0 - height**2)
    unit_sphere = np.stack(
        [ring * np.cos(golden_angle * index), ring * np.sin(golden_angle * index), height], axis=1
    )

    for _ in range(20):
        center = rng.uniform(-1.0, 1.0, 3)
        semi_axes = rng.uniform(0.1, 1.0, 3)
        quaternion = rng.normal(size=4)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, quaternion / np.linalg.norm(quaternion))
        rotation = rotation.reshape(3, 3)
        surface = center + (unit_sphere * semi_axes) @ rotation.T

        for _ in range(5):
            point = center + rng.uniform(-2.5, 2.5, 3)
            if np.sum((rotation.T @ (point - center) / semi_axes) ** 2) <= 1.0:
                continue  # inside: covered by another test
            brute_force = np.min(np.linalg.norm(surface - point, axis=1))
            ours = distance(point, center, semi_axes, jnp.asarray(rotation))
            assert ours <= brute_force + 1e-5  # sampled points can only be farther
            np.testing.assert_allclose(ours, brute_force, atol=2e-3)


def test_point_inside_gives_zero():
    assert distance([0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.3, 0.3]) == 0.0


def test_clearance_uses_the_nearest_active_obstacle():
    obstacles = make_obstacles(
        centers=[[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.5, 0.0]],
        semi_axes=[[0.5] * 3, [0.5] * 3, [0.2] * 3],
        active=[True, True, False],
    )
    np.testing.assert_allclose(clearance(jnp.zeros(3), obstacles, DRONE_RADIUS), 0.4, atol=1e-6)


def test_clearance_without_active_obstacles_is_infinite():
    obstacles = make_obstacles(centers=[[1.0, 0.0, 0.0]], semi_axes=[[0.5] * 3], active=[False])
    assert jnp.isinf(clearance(jnp.zeros(3), obstacles, DRONE_RADIUS))


def test_collision_at_the_edge():
    obstacles = make_obstacles(centers=[[1.0, 0.0, 0.0]], semi_axes=[[0.5] * 3])
    # The drone's surface is 0.01 m from the obstacle, then 0.01 m into it, then its center inside.
    assert not collides(jnp.array([0.39, 0.0, 0.0]), obstacles, DRONE_RADIUS)
    assert collides(jnp.array([0.41, 0.0, 0.0]), obstacles, DRONE_RADIUS)
    assert collides(jnp.array([1.0, 0.0, 0.0]), obstacles, DRONE_RADIUS)


def test_move_obstacles():
    still = make_obstacles(centers=[[1.0, 2.0, 3.0]], semi_axes=[[0.5] * 3])
    np.testing.assert_array_equal(move_obstacles(still, 0.01).centers, still.centers)

    moving = make_obstacles(
        centers=[[1.0, 2.0, 3.0]], semi_axes=[[0.5] * 3], velocities=[[1.0, -2.0, 0.0]]
    )
    np.testing.assert_allclose(move_obstacles(moving, 0.01).centers, [[1.01, 1.98, 3.0]])


def test_many_environments_with_vmap():
    positions = jnp.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 1.0]])
    environments = [
        make_obstacles([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], [[0.3] * 3, [0.4] * 3]),
        make_obstacles([[2.0, 0.0, 0.0], [0.5, 0.5, 0.0]], [[0.3] * 3, [0.1] * 3]),
        make_obstacles([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]], [[0.5, 0.2, 0.3], [0.4] * 3]),
    ]
    batched = jax.tree.map(lambda *fields: jnp.stack(fields), *environments)

    clearances = jax.jit(jax.vmap(clearance, in_axes=(0, 0, None)))(
        positions, batched, DRONE_RADIUS
    )

    for index, obstacles in enumerate(environments):
        single = clearance(positions[index], obstacles, DRONE_RADIUS)
        np.testing.assert_allclose(clearances[index], single, atol=1e-6)
