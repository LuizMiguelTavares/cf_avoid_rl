"""Path check of a scenario: is there a free path from start to goal, how long is the shortest one,
and how hard is the scenario.

Runs offline, once per scenario (scripts/generate_scenarios.py). Distances come from
tasks/obstacles.py, so "free" here means exactly "no collision" in the environment.

The arena is split into voxels. A voxel is free when the drone fits anywhere inside it: its center
is farther from every obstacle than the drone radius plus half the voxel diagonal. Moving between
free neighbor voxels (26 neighbors) is then always collision free, so a path found here is real.
"""

import itertools
from dataclasses import dataclass

import jax
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra

from cf_avoid_rl.tasks.obstacles import Obstacles, clearance

SEGMENT_SAMPLES = 512
WIDEST_ROUTE_STEPS = 12
TWENTY_SIX_NEIGHBORS = np.ones((3, 3, 3), dtype=bool)

clearance_at_points = jax.jit(jax.vmap(clearance, in_axes=(0, None, None)))


@dataclass(frozen=True)
class Grid:
    """Voxel grid over the arena, with the 26-neighbor graph between voxel centers."""

    box_min: np.ndarray
    resolution: float
    shape: tuple[int, int, int]
    centers: np.ndarray  # (number of voxels, 3)
    graph: csr_matrix  # edge weights = distances between neighbor centers

    @property
    def half_diagonal(self) -> float:
        return 0.5 * np.sqrt(3.0) * self.resolution

    def voxel_of(self, point: np.ndarray) -> int:
        """Flat index of the voxel that contains `point`."""
        index = np.floor((point - self.box_min) / self.resolution).astype(int)
        index = np.clip(index, 0, np.array(self.shape) - 1)
        return int(np.ravel_multi_index(index, self.shape))


def make_grid(box_min, box_max, resolution: float) -> Grid:
    """Voxel grid that covers the box [box_min, box_max]."""
    box_min, box_max = np.asarray(box_min, float), np.asarray(box_max, float)
    shape = tuple(int(n) for n in np.round((box_max - box_min) / resolution))
    indices = np.stack(np.unravel_index(np.arange(np.prod(shape)), shape), axis=1)
    centers = box_min + resolution * (indices + 0.5)

    flat = np.arange(np.prod(shape)).reshape(shape)
    sources, targets, lengths = [], [], []
    for offset in itertools.product((-1, 0, 1), repeat=3):
        if offset == (0, 0, 0):
            continue
        source_slices = tuple(slice(max(0, -o), n - max(0, o)) for o, n in zip(offset, shape))
        target_slices = tuple(slice(max(0, o), n - max(0, -o)) for o, n in zip(offset, shape))
        sources.append(flat[source_slices].ravel())
        targets.append(flat[target_slices].ravel())
        lengths.append(np.full(sources[-1].size, resolution * np.linalg.norm(offset)))
    graph = coo_matrix(
        (np.concatenate(lengths), (np.concatenate(sources), np.concatenate(targets))),
        shape=(centers.shape[0], centers.shape[0]),
    ).tocsr()
    return Grid(box_min, resolution, shape, centers, graph)


@dataclass(frozen=True)
class PathCheck:
    """Result of `check_scenario`; the numbers are NaN when there is no path."""

    has_path: bool
    shortest_path_length: float  # m
    straight_line_blocked: bool
    tortuosity: float  # shortest path length / straight-line distance (Perille et al., 2020)
    narrowest_passage: float  # m, drone clearance at the tightest point of the widest route
    angle_over_length: float  # 1/m, sharpness of the turns (Yu et al., FlightBench, 2024)
    path: np.ndarray  # (points, 3) shortest path, for plots


def connected(grid: Grid, passable: np.ndarray, start_voxel: int, goal_voxel: int) -> bool:
    """Whether start and goal voxels are joined through passable voxels."""
    labels, _ = ndimage.label(passable.reshape(grid.shape), structure=TWENTY_SIX_NEIGHBORS)
    labels = labels.ravel()
    return labels[start_voxel] != 0 and labels[start_voxel] == labels[goal_voxel]


def shortest_voxel_path(grid: Grid, free: np.ndarray, start_voxel: int, goal_voxel: int):
    """Voxel indices of the shortest path (Dijkstra) from start to goal through free voxels."""
    kept = np.flatnonzero(free)
    start, goal = np.searchsorted(kept, [start_voxel, goal_voxel])
    _, predecessors = dijkstra(grid.graph[kept][:, kept], indices=start, return_predecessors=True)
    path = [goal]
    while path[-1] != start:
        path.append(predecessors[path[-1]])
    return kept[np.array(path[::-1])]


def segment_is_free(a, b, obstacles: Obstacles, drone_radius: float) -> bool:
    """Whether the drone can fly in a straight line from a to b without collision.

    Clearance changes at most as fast as the position, so sampled points that keep half the sample
    spacing of extra clearance guarantee the whole segment.
    """
    fractions = np.linspace(0.0, 1.0, SEGMENT_SAMPLES)[:, None]
    points = a + fractions * (b - a)
    spacing = np.linalg.norm(b - a) / (SEGMENT_SAMPLES - 1)
    return bool(np.min(clearance_at_points(points, obstacles, drone_radius)) > 0.5 * spacing)


def voxels_crossed(grid: Grid, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Flat indices of every voxel the segment from a to b passes through.

    Walks from voxel to voxel, always crossing the nearest voxel wall (Amanatides and Woo, "A fast
    voxel traversal algorithm for ray tracing", 1987).
    """
    direction = b - a
    voxel = np.clip(
        np.floor((a - grid.box_min) / grid.resolution).astype(int), 0, np.array(grid.shape) - 1
    )
    step = np.sign(direction).astype(int)
    next_wall = grid.box_min + grid.resolution * (voxel + (step > 0))
    moving = direction != 0.0
    safe_direction = np.where(moving, direction, 1.0)
    # Fraction of the segment at which it reaches the next wall, and between walls, on each axis.
    to_next_wall = np.where(moving, (next_wall - a) / safe_direction, np.inf)
    between_walls = np.where(moving, grid.resolution / np.abs(safe_direction), np.inf)

    crossed = [voxel.copy()]
    while np.min(to_next_wall) < 1.0:
        axis = int(np.argmin(to_next_wall))
        voxel[axis] += step[axis]
        to_next_wall[axis] += between_walls[axis]
        crossed.append(voxel.copy())
    crossed = np.clip(np.array(crossed), 0, np.array(grid.shape) - 1)
    return np.ravel_multi_index(crossed.T, grid.shape)


def line_of_sight(
    a, b, grid: Grid, free: np.ndarray, obstacles: Obstacles, drone_radius: float
) -> bool:
    """Whether the drone can fly straight from a to b.

    A segment through free voxels only is surely free (quick); otherwise the exact test decides.
    """
    if np.all(free[voxels_crossed(grid, a, b)]):
        return True
    return segment_is_free(a, b, obstacles, drone_radius)


def shorten_path(
    points: np.ndarray, grid: Grid, free: np.ndarray, obstacles: Obstacles, drone_radius: float
) -> np.ndarray:
    """Remove grid zigzags: from each kept point, jump to the farthest point still in line of sight."""
    kept = [0]
    while kept[-1] < len(points) - 1:
        reach = kept[-1] + 1
        while reach + 1 < len(points) and line_of_sight(
            points[kept[-1]], points[reach + 1], grid, free, obstacles, drone_radius
        ):
            reach += 1
        kept.append(reach)
    return points[kept]


def angle_over_length(path: np.ndarray) -> float:
    """Sum of exp(turn / 30°) - 1 over the turns of the path, divided by its length (FlightBench)."""
    segments = np.diff(path, axis=0)
    length = np.sum(np.linalg.norm(segments, axis=1))
    directions = segments / np.linalg.norm(segments, axis=1, keepdims=True)
    cosines = np.clip(np.sum(directions[:-1] * directions[1:], axis=1), -1.0, 1.0)
    turns = np.arccos(cosines)
    return float(np.sum(np.exp(turns / (np.pi / 6)) - 1.0) / length)


def widest_route_clearance(
    grid: Grid, voxel_clearance: np.ndarray, start_voxel: int, goal_voxel: int
) -> float:
    """Largest clearance c such that some route keeps at least c everywhere (bisection on c)."""
    low = 0.0
    high = min(voxel_clearance[start_voxel], voxel_clearance[goal_voxel])
    if np.isinf(high):
        return np.inf
    for _ in range(WIDEST_ROUTE_STEPS):
        middle = 0.5 * (low + high)
        if connected(grid, voxel_clearance >= middle, start_voxel, goal_voxel):
            low = middle
        else:
            high = middle
    return low


def check_scenario(
    grid: Grid, start: np.ndarray, goal: np.ndarray, obstacles: Obstacles, drone_radius: float
) -> PathCheck:
    """Path from start to goal, its length and the difficulty measures of the scenario."""
    # Inactive slots never block anything: drop them, which saves most of the work in sparse rooms.
    obstacles = jax.tree.map(lambda values: values[obstacles.active], obstacles)
    if obstacles.active.size == 0:
        straight_line = np.stack([start, goal])
        length = float(np.linalg.norm(goal - start))
        return PathCheck(True, length, False, 1.0, np.inf, 0.0, straight_line)

    # Clearance of the drone guaranteed anywhere inside each voxel.
    voxel_clearance = (
        np.asarray(clearance_at_points(grid.centers, obstacles, drone_radius)) - grid.half_diagonal
    )
    free = voxel_clearance > 0.0
    start_voxel, goal_voxel = grid.voxel_of(start), grid.voxel_of(goal)
    if not connected(grid, free, start_voxel, goal_voxel):
        return PathCheck(False, np.nan, True, np.nan, np.nan, np.nan, np.empty((0, 3)))

    straight_line_blocked = not segment_is_free(start, goal, obstacles, drone_radius)
    if straight_line_blocked:
        voxels = shortest_voxel_path(grid, free, start_voxel, goal_voxel)
        # Start and goal lie inside their (free) voxels, so the first and last steps are free.
        points = np.vstack([start, grid.centers[voxels], goal])
        path = shorten_path(points, grid, free, obstacles, drone_radius)
    else:
        path = np.stack([start, goal])

    length = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    return PathCheck(
        has_path=True,
        shortest_path_length=length,
        straight_line_blocked=straight_line_blocked,
        tortuosity=length / float(np.linalg.norm(goal - start)),
        narrowest_passage=widest_route_clearance(grid, voxel_clearance, start_voxel, goal_voxel),
        angle_over_length=angle_over_length(path),
        path=path,
    )
