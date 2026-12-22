"""Scenarios: start, goal, initial drone state and obstacles.

Sampled once, offline, with NumPy (scripts/generate_scenarios.py) and saved in banks; during
training an environment only picks a scenario from a bank.
"""

import json
from dataclasses import fields
from pathlib import Path

import jax
import numpy as np
from flax import struct
from jax import Array

from cf_avoid_rl.config import ArenaConfig, ScenarioConfig
from cf_avoid_rl.tasks.obstacles import Obstacles, distance_to_ellipsoid


@struct.dataclass
class Scenario:
    """One scenario; a bank is the same structure with one more leading axis."""

    level: Array  # curriculum level, an index into obstacle_counts
    start_position: Array  # (3,) m, world frame
    start_rotation: Array  # (3, 3) from the body frame to the world frame
    start_velocity: Array  # (3,) m/s, world frame
    start_angular_velocity: Array  # (3,) rad/s, body frame
    goal: Array  # (3,) m, world frame
    obstacles: Obstacles
    # Results of the path check (tasks/path_check.py)
    shortest_path_length: Array  # m
    straight_line_blocked: Array  # bool
    tortuosity: Array  # shortest path length / straight-line distance
    narrowest_passage: Array  # m, drone clearance at the tightest point of the widest route
    angle_over_length: Array  # 1/m, sharpness of the turns of the shortest path


distance_from_points = jax.jit(jax.vmap(distance_to_ellipsoid, in_axes=(0, None, None, None)))


def rotation_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Rotation matrix from the body frame to the world frame: yaw, then pitch, then roll."""
    cos_roll, sin_roll = np.cos(roll), np.sin(roll)
    cos_pitch, sin_pitch = np.cos(pitch), np.sin(pitch)
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    rotation_z = np.array([[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]])
    rotation_y = np.array(
        [[cos_pitch, 0.0, sin_pitch], [0.0, 1.0, 0.0], [-sin_pitch, 0.0, cos_pitch]]
    )
    rotation_x = np.array([[1.0, 0.0, 0.0], [0.0, cos_roll, -sin_roll], [0.0, sin_roll, cos_roll]])
    return rotation_z @ rotation_y @ rotation_x


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniformly random rotation matrix, from a random unit quaternion."""
    quaternion = rng.normal(size=4)
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def nearest_side_wall(point: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[int, float]:
    """Nearest side wall (0: -x, 1: +x, 2: -y, 3: +y) and the distance to it, inside [low, high]."""
    distances = [point[0] - low[0], high[0] - point[0], point[1] - low[1], high[1] - point[1]]
    return int(np.argmin(distances)), float(np.min(distances))


def sample_start_and_goal(
    rng: np.random.Generator, arena: ArenaConfig, config: ScenarioConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Start and goal near two different side walls, at least the minimum distance apart.

    Both keep `wall_margin` from every wall and lie within `edge_band` past it from a side wall, at
    any height, so the drone always crosses the room.
    """
    low = np.array(arena.box_min) + config.wall_margin
    high = np.array(arena.box_max) - config.wall_margin
    while True:
        start, goal = rng.uniform(low, high), rng.uniform(low, high)
        start_wall, start_depth = nearest_side_wall(start, low, high)
        goal_wall, goal_depth = nearest_side_wall(goal, low, high)
        if (
            max(start_depth, goal_depth) <= config.edge_band
            and start_wall != goal_wall
            and np.linalg.norm(goal - start) >= config.min_start_goal_distance
        ):
            return start, goal


def sample_initial_state(
    rng: np.random.Generator, config: ScenarioConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation (any yaw, small tilt), velocity and angular velocity of the drone at the start."""
    roll, pitch = rng.uniform(-config.max_initial_tilt, config.max_initial_tilt, 2)
    rotation = rotation_from_euler(roll, pitch, rng.uniform(-np.pi, np.pi))
    velocity = rng.uniform(-config.max_initial_velocity, config.max_initial_velocity, 3)
    angular_velocity = rng.uniform(
        -config.max_initial_angular_velocity, config.max_initial_angular_velocity, 3
    )
    return rotation, velocity, angular_velocity


def point_near_path(
    rng: np.random.Generator,
    start: np.ndarray,
    goal: np.ndarray,
    config: ScenarioConfig,
    horizontal_only: bool,
) -> np.ndarray:
    """A point spread evenly within `max_offset_from_path` of a random point of the start-goal line.

    The offset lies in the horizontal plane for poles and in any direction otherwise. Its length is
    max_offset * sqrt(u) in a disk and max_offset * cbrt(u) in a ball, with u uniform in [0, 1]: a
    uniform length would crowd the points near the line.
    """
    on_path = start + rng.uniform(*config.placement_along_path) * (goal - start)
    if horizontal_only:
        angle = rng.uniform(-np.pi, np.pi)
        length = config.max_offset_from_path * np.sqrt(rng.random())
        return on_path + length * np.array([np.cos(angle), np.sin(angle), 0.0])
    direction = rng.normal(size=3)
    length = config.max_offset_from_path * np.cbrt(rng.random())
    return on_path + length * direction / np.linalg.norm(direction)


def sample_obstacle(
    rng: np.random.Generator,
    start: np.ndarray,
    goal: np.ndarray,
    arena: ArenaConfig,
    config: ScenarioConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A pole or a floating ellipsoid, near the straight line from start to goal or anywhere.

    Returns its center, semi-axes and rotation.
    """
    box_min, box_max = np.array(arena.box_min), np.array(arena.box_max)
    is_pole = rng.random() < config.pole_fraction
    if rng.random() < config.near_path_fraction:
        center = point_near_path(rng, start, goal, config, horizontal_only=is_pole)
    else:
        center = rng.uniform(box_min, box_max)

    if is_pole:
        center[2] = 0.5 * (box_min[2] + box_max[2])
        semi_axes = np.array([*rng.uniform(*config.pole_radius_range, 2), config.pole_half_height])
        rotation = rotation_from_euler(0.0, 0.0, rng.uniform(-np.pi, np.pi))
    else:
        semi_axes = rng.uniform(*config.floating_semi_axis_range, 3)
        rotation = random_rotation(rng)

    return np.clip(center, box_min, box_max), semi_axes, rotation


def sample_obstacles(
    rng: np.random.Generator,
    count: int,
    max_obstacles: int,
    start: np.ndarray,
    goal: np.ndarray,
    arena: ArenaConfig,
    config: ScenarioConfig,
) -> Obstacles:
    """`count` active obstacles, each far enough from the start and the goal, in `max_obstacles` slots.

    Inactive slots hold a unit sphere far outside the arena.
    """
    centers = np.full((max_obstacles, 3), 1000.0)
    semi_axes = np.ones((max_obstacles, 3))
    rotations = np.tile(np.eye(3), (max_obstacles, 1, 1))
    endpoints = np.stack([start, goal])

    for slot in range(count):
        while True:
            center, axes, rotation = sample_obstacle(rng, start, goal, arena, config)
            distances = distance_from_points(endpoints, center, axes, rotation)
            if np.min(distances) >= config.min_distance_to_start_and_goal:
                break
        centers[slot], semi_axes[slot], rotations[slot] = center, axes, rotation

    return Obstacles(
        centers=centers,
        semi_axes=semi_axes,
        rotations=rotations,
        velocities=np.zeros((max_obstacles, 3)),
        active=np.arange(max_obstacles) < count,
    )


def scenario_at(bank: Scenario, index) -> Scenario:
    """One scenario of a bank."""
    return jax.tree.map(lambda values: values[index], bank)


DIFFICULTY_MEASURES = ("narrowest_passage", "tortuosity", "angle_over_length")
HARDER_WHEN_SMALLER = ("narrowest_passage",)


def select_by_difficulty(
    bank: Scenario, level: int, measure: str, decile: int, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Indices of up to `count` random scenarios of one level, in one decile of a difficulty measure.

    Decile 1 holds the easiest 10% of the level for that measure, decile 10 the hardest 10%.
    """
    indices = np.flatnonzero(bank.level == level)
    values = np.asarray(getattr(bank, measure))[indices]
    hardness = -values if measure in HARDER_WHEN_SMALLER else values
    easiest_first = indices[np.argsort(hardness, kind="stable")]
    in_decile = np.array_split(easiest_first, 10)[decile - 1]
    return np.sort(rng.choice(in_decile, size=min(count, len(in_decile)), replace=False))


def stack_scenarios(scenarios: list[Scenario]) -> Scenario:
    """Turn a list of scenarios into a bank (one leading axis)."""
    return jax.tree.map(lambda *values: np.stack(values), *scenarios)


def save_bank(path: Path, bank: Scenario, metadata: dict) -> None:
    """Save a bank and its metadata (configuration, seed, commit) in one .npz file."""
    arrays = {
        field.name: getattr(bank, field.name) for field in fields(bank) if field.name != "obstacles"
    }
    for field in fields(bank.obstacles):
        arrays[f"obstacles_{field.name}"] = getattr(bank.obstacles, field.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, metadata=json.dumps(metadata), **arrays)


def load_bank(path: Path) -> tuple[Scenario, dict]:
    """Load a bank saved by `save_bank`, with its metadata."""
    with np.load(path) as data:
        obstacles = Obstacles(
            **{field.name: data[f"obstacles_{field.name}"] for field in fields(Obstacles)}
        )
        values = {
            field.name: data[field.name] for field in fields(Scenario) if field.name != "obstacles"
        }
        metadata = json.loads(str(data["metadata"]))
    return Scenario(obstacles=obstacles, **values), metadata
