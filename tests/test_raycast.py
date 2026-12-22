"""Tests for the analytic ray casting sensor."""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from cf_avoid_rl.sensors.raycast import (
    cast_rays,
    omni_ray_directions,
    ray_box_exit_distance,
    ray_ellipsoid_distance,
)

DIRECTIONS = omni_ray_directions(32, 8, 45.0, 4)
FORWARD = jnp.array([[1.0, 0.0, 0.0]])
BIG_BOX_MIN = jnp.full(3, -10.0)
BIG_BOX_MAX = jnp.full(3, 10.0)
MAX_RANGE = 3.0


def rotation_about_z(angle: float) -> jax.Array:
    cos, sin = np.cos(angle), np.sin(angle)
    return jnp.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def cast_in_big_box(position, rotation, centers, semi_axes, active, directions=DIRECTIONS):
    """Cast rays for one drone, with axis-aligned obstacles, in a box too big to be seen."""
    rotations = jnp.broadcast_to(jnp.eye(3), (len(centers), 3, 3))
    return cast_rays(
        position,
        rotation,
        directions,
        jnp.asarray(centers),
        jnp.asarray(semi_axes),
        rotations,
        jnp.asarray(active),
        BIG_BOX_MIN,
        BIG_BOX_MAX,
        MAX_RANGE,
    )


def test_directions_have_unit_length():
    assert DIRECTIONS.shape == (8, 4, 32, 4, 3)
    np.testing.assert_allclose(jnp.linalg.norm(DIRECTIONS, axis=-1), 1.0, atol=1e-6)


def test_directions_cover_the_field_of_view():
    elevations = np.rad2deg(np.arcsin(DIRECTIONS[..., 2]))
    assert -45.0 < elevations.min() < -43.0
    assert 43.0 < elevations.max() < 45.0

    forward = DIRECTIONS[:, :, 0].mean(axis=(0, 1, 2))
    left = DIRECTIONS[:, :, 8].mean(axis=(0, 1, 2))
    np.testing.assert_allclose(forward / jnp.linalg.norm(forward), [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(left / jnp.linalg.norm(left), [0.0, 1.0, 0.0], atol=1e-6)


def test_sphere_straight_ahead():
    distance = ray_ellipsoid_distance(
        jnp.zeros(3), FORWARD, jnp.array([2.0, 0.0, 0.0]), jnp.full(3, 0.5), jnp.eye(3)
    )
    np.testing.assert_allclose(distance, [1.5], atol=1e-6)


def test_rotated_ellipsoid():
    # The 1 m semi-axis is turned from x to y, so along x only the 0.2 m semi-axis is left.
    distance = ray_ellipsoid_distance(
        jnp.zeros(3),
        FORWARD,
        jnp.array([2.0, 0.0, 0.0]),
        jnp.array([1.0, 0.2, 0.2]),
        rotation_about_z(np.pi / 2),
    )
    np.testing.assert_allclose(distance, [1.8], atol=1e-6)


def test_missed_ellipsoid_gives_infinity():
    away_and_beside = jnp.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    distance = ray_ellipsoid_distance(
        jnp.zeros(3), away_and_beside, jnp.array([2.0, 0.0, 0.0]), jnp.full(3, 0.5), jnp.eye(3)
    )
    assert jnp.all(jnp.isinf(distance))


def test_origin_inside_ellipsoid_gives_zero():
    distance = ray_ellipsoid_distance(
        jnp.array([2.1, 0.0, 0.0]),
        FORWARD,
        jnp.array([2.0, 0.0, 0.0]),
        jnp.full(3, 0.5),
        jnp.eye(3),
    )
    np.testing.assert_allclose(distance, [0.0])


def test_box_exit_distance():
    diagonal = 1.0 / np.sqrt(2.0)
    directions = jnp.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [diagonal, diagonal, 0.0],
        ]
    )
    distance = ray_box_exit_distance(
        jnp.array([0.0, 0.0, 1.5]),
        directions,
        jnp.array([-2.5, -1.7, 0.5]),
        jnp.array([2.5, 1.7, 2.5]),
    )
    np.testing.assert_allclose(distance, [2.5, 1.7, 1.0, 1.0, 1.7 * np.sqrt(2.0)], atol=1e-6)


def test_nothing_in_range_gives_one():
    readings = cast_in_big_box(jnp.zeros(3), jnp.eye(3), [[1.0, 0.0, 0.0]], [[0.3] * 3], [False])
    assert readings.shape == (256,)
    np.testing.assert_allclose(readings, 1.0)


def test_thin_pole_between_sector_centers():
    # A pole of radius 0.1 m at 2.5 m, on the border between azimuth sectors 0 and 1 (5.625°).
    # The center ray of each sector passes 0.25 m away from it; the sub-rays pass 0.06 m away.
    angle = np.deg2rad(5.625)
    pole_center = [[2.5 * np.cos(angle), 2.5 * np.sin(angle), 0.0]]
    pole_semi_axes = [[0.1, 0.1, 10.0]]

    one_ray_per_sector = omni_ray_directions(32, 8, 45.0, 1)
    missed = cast_in_big_box(
        jnp.zeros(3), jnp.eye(3), pole_center, pole_semi_axes, [True], one_ray_per_sector
    )
    np.testing.assert_allclose(missed, 1.0)

    seen = cast_in_big_box(jnp.zeros(3), jnp.eye(3), pole_center, pole_semi_axes, [True])
    sectors = seen.reshape(8, 32)
    assert np.all(sectors[3:5, 0:2] < 0.9)  # middle elevations of sectors 0 and 1
    np.testing.assert_allclose(sectors[:, 2:31], 1.0)


def test_drone_rotation_turns_the_rays():
    # Drone turned 90° to the left: a sphere on the world +y axis is in front of its nose.
    readings = cast_in_big_box(
        jnp.zeros(3), rotation_about_z(np.pi / 2), [[0.0, 1.5, 0.0]], [[0.3] * 3], [True]
    )
    sectors = readings.reshape(8, 32)
    np.testing.assert_allclose(sectors[3:5, 0], (1.5 - 0.3) / MAX_RANGE, atol=0.01)
    np.testing.assert_allclose(sectors[:, 16], 1.0)  # behind the drone


def test_many_drones_with_vmap():
    positions = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    rotations = jnp.stack([jnp.eye(3), rotation_about_z(1.0), rotation_about_z(-2.0)])
    centers = jnp.array([[[1.5, 0.0, 0.0]], [[1.0, 1.0, 0.0]], [[0.0, 2.5, 0.5]]])
    semi_axes = jnp.full((3, 1, 3), 0.3)
    obstacle_rotations = jnp.broadcast_to(jnp.eye(3), (3, 1, 3, 3))
    active = jnp.ones((3, 1), dtype=bool)

    cast_all = jax.jit(
        jax.vmap(cast_rays, in_axes=(0, 0, None, 0, 0, 0, 0, None, None, None)),
        static_argnums=9,
    )
    readings = cast_all(
        positions,
        rotations,
        DIRECTIONS,
        centers,
        semi_axes,
        obstacle_rotations,
        active,
        BIG_BOX_MIN,
        BIG_BOX_MAX,
        MAX_RANGE,
    )

    assert readings.shape == (3, 256)
    for drone in range(3):
        single = cast_in_big_box(
            positions[drone], rotations[drone], centers[drone], semi_axes[drone], active[drone]
        )
        np.testing.assert_allclose(readings[drone], single, atol=1e-6)


def test_matches_mujoco_ray_casting():
    """Compare with MuJoCo's own ray casting (mj_ray, the C version of mjx.ray) in float64."""
    rng = np.random.default_rng(0)
    num_ellipsoids, num_rays = 10, 2000

    # Ellipsoids 3 to 4 m from the origin, so no ray origin is inside one.
    centers = rng.normal(size=(num_ellipsoids, 3))
    centers *= rng.uniform(3.0, 4.0, (num_ellipsoids, 1)) / np.linalg.norm(centers, axis=1)[:, None]
    semi_axes = rng.uniform(0.1, 0.8, (num_ellipsoids, 3))
    quaternions = rng.normal(size=(num_ellipsoids, 4))
    quaternions /= np.linalg.norm(quaternions, axis=1)[:, None]
    rotations = np.zeros((num_ellipsoids, 9))
    for rotation, quaternion in zip(rotations, quaternions):
        mujoco.mju_quat2Mat(rotation, quaternion)
    rotations = rotations.reshape(num_ellipsoids, 3, 3)

    geoms = "".join(
        f'<geom type="ellipsoid" size="{" ".join(map(str, size))}" '
        f'pos="{" ".join(map(str, center))}" quat="{" ".join(map(str, quaternion))}"/>'
        for size, center, quaternion in zip(semi_axes, centers, quaternions)
    )
    model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{geoms}</worldbody></mujoco>")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Half the rays point anywhere; the other half aim near an ellipsoid, to get many hits.
    origins = rng.uniform(-0.5, 0.5, (num_rays, 3))
    targets = rng.normal(size=(num_rays, 3))
    aimed = num_rays // 2
    targets[aimed:] = (
        centers[rng.integers(num_ellipsoids, size=num_rays - aimed)]
        + rng.normal(scale=0.25, size=(num_rays - aimed, 3))
        - origins[aimed:]
    )
    directions = targets / np.linalg.norm(targets, axis=1)[:, None]

    geom_id = np.zeros(1, dtype=np.int32)
    expected = np.array(
        [
            mujoco.mj_ray(model, data, origin, direction, None, True, -1, geom_id)
            for origin, direction in zip(origins, directions)
        ]
    )
    expected[expected < 0] = np.inf

    def nearest_hit(origin, direction):
        distances = jax.vmap(ray_ellipsoid_distance, in_axes=(None, None, 0, 0, 0))(
            origin,
            direction[None],
            jnp.asarray(centers),
            jnp.asarray(semi_axes),
            jnp.asarray(rotations),
        )
        return jnp.min(distances)

    ours = np.asarray(jax.jit(jax.vmap(nearest_hit))(jnp.asarray(origins), jnp.asarray(directions)))

    assert np.mean(np.isfinite(expected)) > 0.25
    np.testing.assert_array_equal(np.isinf(ours), np.isinf(expected))
    hits = np.isfinite(expected)
    np.testing.assert_allclose(ours[hits], expected[hits], atol=1e-4)
