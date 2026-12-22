"""Tests for the path check."""

import numpy as np
import pytest

from cf_avoid_rl.tasks.obstacles import Obstacles
from cf_avoid_rl.tasks.path_check import (
    angle_over_length,
    check_scenario,
    make_grid,
    segment_is_free,
)

BOX_MIN, BOX_MAX = [-2.5, -1.7, 0.5], [2.5, 1.7, 2.5]
GRID = make_grid(BOX_MIN, BOX_MAX, 0.1)
DRONE_RADIUS = 0.1
MAX_OBSTACLES = 10


def obstacles_from(centers, semi_axes) -> Obstacles:
    """Axis-aligned obstacles in the first slots; the other slots are inactive."""
    count = len(centers)
    all_centers = np.full((MAX_OBSTACLES, 3), 1000.0)
    all_semi_axes = np.ones((MAX_OBSTACLES, 3))
    all_centers[:count] = np.reshape(centers, (-1, 3))
    all_semi_axes[:count] = np.reshape(semi_axes, (-1, 3))
    return Obstacles(
        centers=all_centers,
        semi_axes=all_semi_axes,
        rotations=np.tile(np.eye(3), (MAX_OBSTACLES, 1, 1)),
        velocities=np.zeros((MAX_OBSTACLES, 3)),
        active=np.arange(MAX_OBSTACLES) < count,
    )


def poles_across_the_room(y_positions) -> Obstacles:
    """Poles 0.5 m wide on the line x = 0."""
    centers = [[0.0, y, 1.5] for y in y_positions]
    return obstacles_from(centers, [[0.25, 0.25, 10.0]] * len(centers))


def test_grid_covers_the_arena():
    assert GRID.shape == (50, 34, 20)
    np.testing.assert_allclose(GRID.centers.min(axis=0), np.array(BOX_MIN) + 0.05)
    np.testing.assert_allclose(GRID.centers.max(axis=0), np.array(BOX_MAX) - 0.05)
    assert GRID.voxel_of(np.array(BOX_MIN) + 0.01) == 0


def test_empty_arena():
    start, goal = np.array([-2.0, 0.0, 1.5]), np.array([2.0, 0.0, 1.5])
    result = check_scenario(GRID, start, goal, obstacles_from([], []), DRONE_RADIUS)
    assert result.has_path and not result.straight_line_blocked
    assert result.shortest_path_length == pytest.approx(4.0)
    assert result.tortuosity == pytest.approx(1.0)
    assert result.angle_over_length == 0.0
    assert np.isinf(result.narrowest_passage)


def test_wall_of_poles_has_no_path():
    # Poles 0.4 m apart and 0.5 m wide overlap, from wall to wall.
    wall = poles_across_the_room(np.arange(-1.6, 1.7, 0.4))
    start, goal = np.array([-2.0, 0.0, 1.5]), np.array([2.0, 0.0, 1.5])
    assert not check_scenario(GRID, start, goal, wall, DRONE_RADIUS).has_path


def test_gap_in_the_wall():
    # Without the three middle poles, the gap between pole surfaces goes from y = -0.55 to 0.55.
    wall = poles_across_the_room([-1.6, -1.2, -0.8, 0.8, 1.2, 1.6])

    # Straight through the gap: the tightest point is a voxel center 0.05 m from the gap middle,
    # 0.5 m from the poles' surface, minus the drone radius and half the voxel diagonal.
    start, goal = np.array([-2.0, 0.0, 1.5]), np.array([2.0, 0.0, 1.5])
    straight = check_scenario(GRID, start, goal, wall, DRONE_RADIUS)
    assert not straight.straight_line_blocked
    expected = np.hypot(0.75, 0.05) - 0.25 - DRONE_RADIUS - GRID.half_diagonal
    assert straight.narrowest_passage == pytest.approx(expected, abs=0.005)

    # Blocked straight line: the drone center detours to y = -0.45 (pole surface + drone radius)
    # at x = 0; the grid margin makes the path a little longer than that.
    start, goal = np.array([-2.0, -1.2, 1.5]), np.array([2.0, -1.2, 1.5])
    detour = check_scenario(GRID, start, goal, wall, DRONE_RADIUS)
    assert detour.has_path and detour.straight_line_blocked
    shortest_possible = 2 * np.hypot(2.0, 1.2 - 0.55 + DRONE_RADIUS)
    assert shortest_possible < detour.shortest_path_length < shortest_possible + 0.15
    assert detour.tortuosity == pytest.approx(detour.shortest_path_length / 4.0)
    assert detour.angle_over_length > 0.0


def test_segment_is_free():
    sphere = obstacles_from([[0.0, 0.0, 1.5]], [[0.3, 0.3, 0.3]])
    # Passing 0.2 m from the surface is free; passing 0.05 m from it hits the 0.1 m drone.
    assert segment_is_free(
        np.array([-1.0, 0.5, 1.5]), np.array([1.0, 0.5, 1.5]), sphere, DRONE_RADIUS
    )
    assert not segment_is_free(
        np.array([-1.0, 0.35, 1.5]), np.array([1.0, 0.35, 1.5]), sphere, DRONE_RADIUS
    )


def test_angle_over_length():
    straight = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert angle_over_length(straight) == pytest.approx(0.0, abs=1e-12)
    right_angle = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    assert angle_over_length(right_angle) == pytest.approx((np.exp(3.0) - 1.0) / 2.0)
