"""Parts of the observation, for one environment.

Each part is a function of a `DroneView` that returns a 1-D array; the task YAML lists the parts and
their order. Vectors are given in the drone's body frame, as an onboard sensor would see them.
"""

import jax.numpy as jnp
from flax import struct
from jax import Array

from cf_avoid_rl.geometry import matrix_times_vector


@struct.dataclass
class DroneView:
    """What the observation is built from, for one environment."""

    position: Array  # (3,) m, world frame
    rotation: Array  # (3, 3) from the body frame to the world frame
    velocity: Array  # (3,) m/s, world frame
    angular_velocity: Array  # (3,) rad/s, body frame
    goal: Array  # (3,) m, world frame
    rays: Array  # (sectors,) distance / range, from sensors/raycast.py
    previous_action: Array  # (4,) in [-1, 1]


def to_body_frame(rotation: Array, vector: Array) -> Array:
    return jnp.stack(matrix_times_vector(rotation.T, vector))


def goal_vector(view: DroneView) -> Array:
    """From the drone to the goal, in the body frame (m)."""
    return to_body_frame(view.rotation, view.goal - view.position)


def velocity(view: DroneView) -> Array:
    """Linear velocity in the body frame (m/s)."""
    return to_body_frame(view.rotation, view.velocity)


def rotation_matrix(view: DroneView) -> Array:
    """The 9 entries of the rotation matrix, row by row: they give the direction of gravity."""
    return view.rotation.reshape(9)


def angular_velocity(view: DroneView) -> Array:
    """Body rates (rad/s), as the gyroscope measures them."""
    return view.angular_velocity


def rays(view: DroneView) -> Array:
    """Normalized lidar distances: 0 = touching, 1 = nothing within range."""
    return view.rays


def previous_action(view: DroneView) -> Array:
    """The last action, which helps with smooth commands and actuator delay."""
    return view.previous_action


OBSERVATION_PARTS = {
    "goal_vector": goal_vector,
    "velocity": velocity,
    "rotation_matrix": rotation_matrix,
    "angular_velocity": angular_velocity,
    "rays": rays,
    "previous_action": previous_action,
}
