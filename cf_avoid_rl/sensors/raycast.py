"""Analytic ray casting against ellipsoids and the arena walls, shaped like an Ouster lidar.

Everything is computed for one drone; `jax.vmap` runs it for many drones in parallel.

Vector math is written component by component (x, y, z) instead of with matrix products: on GPU,
XLA then fuses the whole computation into one kernel (about 10 times faster), and it avoids the
reduced precision that JAX uses by default for float32 matrix products on recent NVIDIA GPUs.
"""

import jax
import jax.numpy as jnp
from jax import Array


def omni_ray_directions(
    num_azimuth_sectors: int,
    num_elevation_sectors: int,
    max_elevation_deg: float,
    rays_per_sector_side: int,
) -> Array:
    """Unit ray directions in the body frame (FLU), shape (elevations, k, azimuths, k, 3).

    The full circle of azimuth and ±max_elevation_deg of elevation are split into sectors, and each
    sector is sampled by a k × k grid of rays (k = rays_per_sector_side). Azimuth sector 0 faces
    forward (+x) and azimuth grows toward the left (+y); elevation sector 0 is the lowest.
    """
    k = rays_per_sector_side
    azimuth_step = 2 * jnp.pi / (num_azimuth_sectors * k)
    azimuths = -jnp.pi / num_azimuth_sectors + azimuth_step * (
        jnp.arange(num_azimuth_sectors * k) + 0.5
    )
    max_elevation = jnp.deg2rad(max_elevation_deg)
    elevation_step = 2 * max_elevation / (num_elevation_sectors * k)
    elevations = -max_elevation + elevation_step * (jnp.arange(num_elevation_sectors * k) + 0.5)

    elevation, azimuth = jnp.meshgrid(elevations, azimuths, indexing="ij")
    directions = jnp.stack(
        [
            jnp.cos(elevation) * jnp.cos(azimuth),
            jnp.cos(elevation) * jnp.sin(azimuth),
            jnp.sin(elevation),
        ],
        axis=-1,
    )
    return directions.reshape(num_elevation_sectors, k, num_azimuth_sectors, k, 3)


def matrix_times_vector(matrix: Array, vectors: Array) -> tuple[Array, Array, Array]:
    """Return the x, y, z components of matrix @ v for every v in `vectors` (shape (..., 3))."""
    x, y, z = vectors[..., 0], vectors[..., 1], vectors[..., 2]
    return (
        matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2] * z,
        matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2] * z,
        matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2] * z,
    )


def ray_ellipsoid_distance(
    origin: Array, directions: Array, center: Array, semi_axes: Array, rotation: Array
) -> Array:
    """Distance along each unit ray to one ellipsoid: inf if missed, 0 if the origin is inside.

    `rotation` takes the ellipsoid's frame to the world frame. In the ellipsoid's frame, scaled by
    its semi-axes, the ellipsoid is the unit sphere and the hit is a root of a quadratic in the
    distance.
    """
    to_unit_sphere = rotation.T / semi_axes[:, None]
    origin_x, origin_y, origin_z = matrix_times_vector(to_unit_sphere, origin - center)
    direction_x, direction_y, direction_z = matrix_times_vector(to_unit_sphere, directions)

    # |origin + distance * direction|^2 = 1 in unit-sphere space; b is half the linear coefficient.
    a = direction_x**2 + direction_y**2 + direction_z**2
    b = direction_x * origin_x + direction_y * origin_y + direction_z * origin_z
    c = origin_x**2 + origin_y**2 + origin_z**2 - 1.0
    discriminant = b**2 - a * c
    nearest_root = (-b - jnp.sqrt(jnp.maximum(discriminant, 0.0))) / a

    hit = (discriminant >= 0.0) & (nearest_root >= 0.0)
    distance = jnp.where(hit, nearest_root, jnp.inf)
    origin_inside = c < 0.0
    return jnp.where(origin_inside, 0.0, distance)


def ray_box_exit_distance(
    origin: Array, directions: Array, box_min: Array, box_max: Array
) -> Array:
    """Distance along each unit ray from a point inside an axis-aligned box to the box walls."""
    distance = jnp.full(directions.shape[:-1], jnp.inf)
    for axis in range(3):
        direction = directions[..., axis]
        wall = jnp.where(direction > 0.0, box_max[axis], box_min[axis])
        safe_direction = jnp.where(direction == 0.0, 1.0, direction)
        distance_to_wall = jnp.where(
            direction == 0.0, jnp.inf, (wall - origin[axis]) / safe_direction
        )
        distance = jnp.minimum(distance, distance_to_wall)
    return distance


def cast_rays(
    position: Array,
    rotation: Array,
    ray_directions: Array,
    obstacle_centers: Array,
    obstacle_semi_axes: Array,
    obstacle_rotations: Array,
    obstacle_active: Array,
    box_min: Array,
    box_max: Array,
    max_range: float,
) -> Array:
    """Normalized distance seen in each sector by one drone, shape (elevations * azimuths,).

    Each value is the nearest hit among the sector's rays divided by `max_range`, in [0, 1]:
    0 = touching, 1 = nothing within range. Rays start at the drone's center; `rotation` takes the
    body frame to the world frame; `ray_directions` comes from `omni_ray_directions`. Inactive
    obstacles are ignored.
    """
    directions = jnp.stack(matrix_times_vector(rotation, ray_directions), axis=-1)

    def distance_to_obstacle(center, semi_axes, obstacle_rotation, active):
        distance = ray_ellipsoid_distance(
            position, directions, center, semi_axes, obstacle_rotation
        )
        return jnp.where(active, distance, jnp.inf)

    obstacle_distances = jax.vmap(distance_to_obstacle)(
        obstacle_centers, obstacle_semi_axes, obstacle_rotations, obstacle_active
    )
    nearest = jnp.min(obstacle_distances, axis=0)
    nearest = jnp.minimum(nearest, ray_box_exit_distance(position, directions, box_min, box_max))

    sector_distances = jnp.min(nearest, axis=(1, 3))  # nearest among the k × k rays of each sector
    return (jnp.clip(sector_distances, 0.0, max_range) / max_range).reshape(-1)
