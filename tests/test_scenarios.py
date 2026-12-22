"""Tests for the configuration files and the scenario sampling."""

import dataclasses

import jax
import numpy as np
import pytest
from hydra import compose, initialize
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from cf_avoid_rl.config import GenerateScenariosConfig
from cf_avoid_rl.tasks.obstacles import distance_to_ellipsoid
from cf_avoid_rl.tasks.scenarios import (
    Scenario,
    load_bank,
    nearest_side_wall,
    point_near_path,
    sample_initial_state,
    sample_obstacles,
    sample_start_and_goal,
    save_bank,
    select_by_difficulty,
    stack_scenarios,
)

ConfigStore.instance().store(name="generate_scenarios_schema", node=GenerateScenariosConfig)


@pytest.fixture(scope="module")
def config() -> GenerateScenariosConfig:
    """The configuration of scripts/generate_scenarios.py, checked against its schema."""
    with initialize(config_path="../configs", version_base="1.3"):
        return OmegaConf.to_object(compose("generate_scenarios"))


def is_rotation(matrix) -> bool:
    return np.allclose(matrix @ matrix.T, np.eye(3)) and np.isclose(np.linalg.det(matrix), 1.0)


def test_configuration_files_match_the_schemas(config):
    assert config.drone.collision_radius == 0.1
    assert config.task.scenarios.obstacle_counts == [0, 2, 4, 6, 8, 10]
    assert config.task.max_obstacles >= max(config.task.scenarios.obstacle_counts)


def test_start_and_goal(config):
    rng = np.random.default_rng(0)
    scenarios = config.task.scenarios
    low = np.array(config.arena.box_min) + scenarios.wall_margin
    high = np.array(config.arena.box_max) - scenarios.wall_margin
    for _ in range(200):
        start, goal = sample_start_and_goal(rng, config.arena, scenarios)
        walls = []
        for point in (start, goal):
            assert np.all(point >= low) and np.all(point <= high)
            wall, depth = nearest_side_wall(point, low, high)
            assert depth <= scenarios.edge_band
            walls.append(wall)
        assert walls[0] != walls[1]
        assert np.linalg.norm(goal - start) >= scenarios.min_start_goal_distance


def test_initial_state(config):
    rng = np.random.default_rng(0)
    scenarios = config.task.scenarios
    for _ in range(200):
        rotation, velocity, angular_velocity = sample_initial_state(rng, scenarios)
        assert is_rotation(rotation)
        tilt = np.arccos(np.clip(rotation[2, 2], -1.0, 1.0))  # body z from world z
        assert tilt <= np.sqrt(2.0) * scenarios.max_initial_tilt + 1e-9
        assert np.all(np.abs(velocity) <= scenarios.max_initial_velocity)
        assert np.all(np.abs(angular_velocity) <= scenarios.max_initial_angular_velocity)


def test_obstacles(config):
    rng = np.random.default_rng(0)
    scenarios = config.task.scenarios
    start, goal = sample_start_and_goal(rng, config.arena, scenarios)
    obstacles = sample_obstacles(
        rng, 10, config.task.max_obstacles, start, goal, config.arena, scenarios
    )

    assert obstacles.active.sum() == 10
    for slot in range(10):
        center = obstacles.centers[slot]
        semi_axes, rotation = obstacles.semi_axes[slot], obstacles.rotations[slot]
        assert is_rotation(rotation)
        assert np.all(center >= config.arena.box_min) and np.all(center <= config.arena.box_max)
        for point in (start, goal):
            distance = distance_to_ellipsoid(point, center, semi_axes, rotation)
            assert distance >= scenarios.min_distance_to_start_and_goal - 1e-5
        if semi_axes[2] == scenarios.pole_half_height:  # poles stand upright
            np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, 1.0], atol=1e-12)


def test_same_seed_gives_the_same_obstacles(config):
    def sample(seed):
        rng = np.random.default_rng(seed)
        start, goal = sample_start_and_goal(rng, config.arena, config.task.scenarios)
        return sample_obstacles(rng, 6, 10, start, goal, config.arena, config.task.scenarios)

    first, second = sample(7), sample(7)
    jax.tree.map(np.testing.assert_array_equal, first, second)


def test_bank_round_trip(config, tmp_path):
    rng = np.random.default_rng(0)
    scenarios = []
    for level in range(3):
        start, goal = sample_start_and_goal(rng, config.arena, config.task.scenarios)
        rotation, velocity, angular_velocity = sample_initial_state(rng, config.task.scenarios)
        obstacles = sample_obstacles(
            rng, 2 * level, 10, start, goal, config.arena, config.task.scenarios
        )
        scenarios.append(
            Scenario(
                level=np.int32(level),
                start_position=start,
                start_rotation=rotation,
                start_velocity=velocity,
                start_angular_velocity=angular_velocity,
                goal=goal,
                obstacles=obstacles,
                shortest_path_length=4.0 + level,
                straight_line_blocked=level > 0,
                tortuosity=1.0 + 0.1 * level,
                narrowest_passage=0.3,
                angle_over_length=0.5 * level,
            )
        )
    bank = stack_scenarios(scenarios)

    save_bank(tmp_path / "bank.npz", bank, {"seed": 3})
    loaded, metadata = load_bank(tmp_path / "bank.npz")

    assert metadata == {"seed": 3}
    jax.tree.map(np.testing.assert_array_equal, loaded, bank)


def test_select_by_difficulty():
    # Level 1 holds tortuosities 1.00, 1.01, ... 1.99; level 0 holds other scenarios.
    count = 100
    bank = Scenario(
        level=np.repeat([0, 1], count),
        start_position=np.zeros((2 * count, 3)),
        start_rotation=np.tile(np.eye(3), (2 * count, 1, 1)),
        start_velocity=np.zeros((2 * count, 3)),
        start_angular_velocity=np.zeros((2 * count, 3)),
        goal=np.zeros((2 * count, 3)),
        obstacles=None,
        shortest_path_length=np.zeros(2 * count),
        straight_line_blocked=np.zeros(2 * count, dtype=bool),
        tortuosity=np.concatenate([np.full(count, 5.0), 1.0 + np.arange(count) / 100]),
        narrowest_passage=np.concatenate([np.zeros(count), np.arange(count) / 100]),
        angle_over_length=np.zeros(2 * count),
    )
    rng = np.random.default_rng(0)

    hardest = select_by_difficulty(bank, 1, "tortuosity", 10, 5, rng)
    assert len(hardest) == 5
    assert np.all(bank.level[hardest] == 1) and np.all(bank.tortuosity[hardest] >= 1.9)

    # For the narrowest passage, smaller is harder.
    narrowest = select_by_difficulty(bank, 1, "narrowest_passage", 10, 20, rng)
    assert len(narrowest) == 10  # the decile holds only 10 scenarios
    assert np.all(bank.narrowest_passage[narrowest] < 0.1)


def test_points_near_path_spread_evenly(config):
    # With the point on the path fixed at the middle, the offsets fill a disk (poles) or a ball
    # evenly: a quarter of the disk and an eighth of the ball lie within half the radius.
    scenarios = dataclasses.replace(config.task.scenarios, placement_along_path=[0.5, 0.5])
    start, goal = np.array([-1.0, 0.0, 1.5]), np.array([1.0, 0.0, 1.5])
    rng = np.random.default_rng(0)
    for horizontal_only, expected in ((True, 1 / 4), (False, 1 / 8)):
        offsets = np.array(
            [point_near_path(rng, start, goal, scenarios, horizontal_only) for _ in range(20000)]
        )
        lengths = np.linalg.norm(offsets - 0.5 * (start + goal), axis=1)
        assert np.all(lengths <= scenarios.max_offset_from_path + 1e-12)
        within_half = np.mean(lengths < 0.5 * scenarios.max_offset_from_path)
        assert within_half == pytest.approx(expected, abs=0.02)
        if horizontal_only:
            np.testing.assert_allclose(offsets[:, 2], 1.5)
