"""Helpers shared by the tests: configuration files and hand-made scenarios."""

import dataclasses
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from cf_avoid_rl.config import ArenaConfig, DroneConfig, RewardConfig, SensorConfig, TaskConfig
from cf_avoid_rl.envs.obstacle_avoidance_env import ObstacleAvoidanceEnv
from cf_avoid_rl.tasks.obstacles import Obstacles
from cf_avoid_rl.tasks.scenarios import Scenario, rotation_from_euler

CONFIGS = Path(__file__).parents[1] / "configs"
MAX_OBSTACLES = 10


def load(group: str, name: str, schema):
    """A configuration file, checked against its dataclass."""
    file = OmegaConf.load(CONFIGS / group / f"{name}.yaml")
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(schema), file))


def make_scenario(level, start, goal, yaw=0.0, velocity=(0.0, 0.0, 0.0), sphere=None) -> Scenario:
    """A hand-made scenario, with at most one spherical obstacle (center, radius)."""
    centers, semi_axes = np.full((MAX_OBSTACLES, 3), 1000.0), np.ones((MAX_OBSTACLES, 3))
    active = np.zeros(MAX_OBSTACLES, dtype=bool)
    if sphere is not None:
        centers[0], semi_axes[0], active[0] = sphere[0], sphere[1], True
    start, goal = np.array(start, dtype=float), np.array(goal, dtype=float)
    return Scenario(
        level=np.int32(level),
        start_position=start,
        start_rotation=rotation_from_euler(0.0, 0.0, yaw),
        start_velocity=np.array(velocity, dtype=float),
        start_angular_velocity=np.zeros(3),
        goal=goal,
        obstacles=Obstacles(
            centers=centers,
            semi_axes=semi_axes,
            rotations=np.tile(np.eye(3), (MAX_OBSTACLES, 1, 1)),
            velocities=np.zeros((MAX_OBSTACLES, 3)),
            active=active,
        ),
        shortest_path_length=np.linalg.norm(goal - start),
        straight_line_blocked=False,
        tortuosity=1.0,
        narrowest_passage=np.inf,
        angle_over_length=0.0,
    )


def make_env(
    bank: Scenario, num_envs: int, reward_weights: dict[str, float] | None = None
) -> ObstacleAvoidanceEnv:
    """The obstacle avoidance environment with the project's configuration files, on the CPU.

    `reward_weights` replaces the weights of the first training's reward.
    """
    reward = load("reward", "first_training", RewardConfig)
    if reward_weights is not None:
        reward = dataclasses.replace(reward, weights=reward_weights)
    return ObstacleAvoidanceEnv(
        load("drone", "cf21B_500", DroneConfig),
        load("arena", "lab", ArenaConfig),
        load("sensor", "omni", SensorConfig),
        load("task", "obstacle_avoidance", TaskConfig),
        reward,
        bank,
        num_envs,
        device="cpu",
    )
