"""Draw scenarios from a bank, seen from the top and from the side, with their shortest path.

    uv run python scripts/plot_scenarios.py scenarios/evaluation.npz --count 6
    uv run python scripts/plot_scenarios.py scenarios/small/train.npz \
        --obstacles 10 --measure tortuosity --decile 10

Without --obstacles the scenarios are drawn at random from the whole bank.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Rectangle
from omegaconf import OmegaConf

from cf_avoid_rl.tasks.path_check import check_scenario, make_grid
from cf_avoid_rl.tasks.scenarios import (
    DIFFICULTY_MEASURES,
    load_bank,
    scenario_at,
    select_by_difficulty,
)

VIEWS = {"top": (0, 1), "side": (0, 2)}  # axes shown in each view: x-y and x-z


def draw_ellipsoid(axes, center, semi_axes, rotation, view):
    """Draw the exact shadow of an ellipsoid on the plane of the view."""
    shape = rotation @ np.diag(semi_axes**2) @ rotation.T
    kept = list(VIEWS[view])
    eigenvalues, eigenvectors = np.linalg.eigh(shape[np.ix_(kept, kept)])
    angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))
    width, height = 2 * np.sqrt(eigenvalues[1]), 2 * np.sqrt(eigenvalues[0])
    axes.add_patch(
        Ellipse(center[kept], width, height, angle=angle, color="gray", alpha=0.5, linewidth=0)
    )


def draw_scenario(axes_pair, scenario, grid, drone_radius, box_min, box_max):
    obstacles = scenario.obstacles
    start, goal = scenario.start_position, scenario.goal
    path = check_scenario(grid, start, goal, obstacles, drone_radius).path

    for axes, view in zip(axes_pair, VIEWS):
        first, second = VIEWS[view]
        axes.add_patch(
            Rectangle(
                (box_min[first], box_min[second]),
                box_max[first] - box_min[first],
                box_max[second] - box_min[second],
                fill=False,
                linewidth=1.5,
            )
        )
        for slot in np.flatnonzero(obstacles.active):
            draw_ellipsoid(
                axes,
                obstacles.centers[slot],
                obstacles.semi_axes[slot],
                obstacles.rotations[slot],
                view,
            )
        axes.plot(*np.stack([start, goal])[:, [first, second]].T, "k:", linewidth=1)
        axes.plot(path[:, first], path[:, second], "b-", linewidth=1.5)
        axes.plot(start[first], start[second], "go", markersize=7)
        axes.plot(goal[first], goal[second], "r*", markersize=11)
        axes.set_xlim(box_min[first] - 0.1, box_max[first] + 0.1)
        axes.set_ylim(box_min[second] - 0.1, box_max[second] + 0.1)
        axes.set_aspect("equal")
        axes.set_title(view, fontsize=8)

    axes_pair[0].set_ylabel(
        f"{int(obstacles.active.sum())} obstacles\n"
        f"tortuosity {scenario.tortuosity:.2f}\n"
        f"narrowest {scenario.narrowest_passage:.2f} m\n"
        f"AOL {scenario.angle_over_length:.2f} 1/m",
        fontsize=8,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bank", type=Path)
    parser.add_argument("--obstacles", type=int, help="curriculum level, by count")
    parser.add_argument("--measure", choices=DIFFICULTY_MEASURES, default="narrowest_passage")
    parser.add_argument("--decile", type=int, choices=range(1, 11), default=10, help="10 = hardest")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/plots/scenarios.png"))
    arguments = parser.parse_args()

    bank, metadata = load_bank(arguments.bank)
    config = OmegaConf.create(metadata["config"])
    box_min, box_max = np.array(config.arena.box_min), np.array(config.arena.box_max)
    grid = make_grid(box_min, box_max, config.grid_resolution)

    rng = np.random.default_rng(arguments.seed)
    if arguments.obstacles is None:
        chosen = np.sort(rng.choice(len(bank.level), arguments.count, replace=False))
    else:
        level = list(config.task.scenarios.obstacle_counts).index(arguments.obstacles)
        chosen = select_by_difficulty(
            bank, level, arguments.measure, arguments.decile, arguments.count, rng
        )
    figure, axes = plt.subplots(len(chosen), 2, figsize=(10, 2.6 * len(chosen)), squeeze=False)
    for row, index in enumerate(chosen):
        scenario = scenario_at(bank, index)
        draw_scenario(axes[row], scenario, grid, config.drone.collision_radius, box_min, box_max)

    figure.tight_layout()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.output, dpi=110)
    print(f"saved {arguments.output}")


if __name__ == "__main__":
    main()
