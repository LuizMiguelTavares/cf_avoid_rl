"""Interactive 3D view of scenarios and their shortest path, in the browser.

    uv run python scripts/view_scenarios.py scenarios/small/train.npz \
        --obstacles 10 --measure narrowest_passage --decile 10 --count 6

The path is drawn as a tube as wide as the drone: where the tube touches an obstacle, the drone
passes that close. Pick another scenario in the menu at the top left.

With --results (a folder written by scripts/evaluate.py, for the same bank) the flown trajectories
are drawn too, and --outcome picks scenarios that ended that way:

    uv run python scripts/view_scenarios.py scenarios/evaluation.npz \
        --results results/evaluation/straight_line --obstacles 6 --outcome collided
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from omegaconf import OmegaConf

from cf_avoid_rl.evaluation import OUTCOMES
from cf_avoid_rl.tasks.path_check import check_scenario, make_grid
from cf_avoid_rl.tasks.scenarios import (
    DIFFICULTY_MEASURES,
    load_bank,
    scenario_at,
    select_by_difficulty,
)

Mesh = tuple[np.ndarray, np.ndarray]  # vertices (V, 3) and triangles (T, 3)
OUTCOME_COLORS = {
    "reached_goal": "green",
    "collided": "red",
    "left_arena": "orange",
    "timed_out": "purple",
}


def ellipsoid_mesh(center, semi_axes, rotation, rows: int = 14, columns: int = 24) -> Mesh:
    """Triangles of an ellipsoid surface (a latitude-longitude grid of the unit sphere, stretched)."""
    latitude = np.linspace(0.0, np.pi, rows + 1)[:, None]
    longitude = np.linspace(0.0, 2 * np.pi, columns, endpoint=False)[None, :]
    unit_sphere = np.stack(
        [
            np.sin(latitude) * np.cos(longitude),
            np.sin(latitude) * np.sin(longitude),
            np.cos(latitude) * np.ones_like(longitude),
        ],
        axis=-1,
    ).reshape(-1, 3)
    vertices = center + (unit_sphere * semi_axes) @ rotation.T

    triangles = []
    for row in range(rows):
        for column in range(columns):
            here, right = row * columns + column, row * columns + (column + 1) % columns
            below, below_right = here + columns, right + columns
            triangles += [(here, below, right), (right, below, below_right)]
    return vertices, np.array(triangles)


def cylinder_mesh(a, b, radius: float, sides: int = 20) -> Mesh:
    """Triangles of the side of a cylinder from a to b."""
    axis = (b - a) / np.linalg.norm(b - a)
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(axis, helper)
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    angles = np.linspace(0.0, 2 * np.pi, sides, endpoint=False)[:, None]
    ring = radius * (np.cos(angles) * first + np.sin(angles) * second)
    vertices = np.vstack([a + ring, b + ring])

    triangles = []
    for side in range(sides):
        next_side = (side + 1) % sides
        triangles += [(side, next_side, sides + side), (next_side, sides + next_side, sides + side)]
    return vertices, np.array(triangles)


def tube_mesh(path: np.ndarray, radius: float) -> Mesh:
    """The volume swept by a sphere of `radius` along the path: cylinders joined by spheres."""
    pieces = [cylinder_mesh(a, b, radius) for a, b in itertools.pairwise(path)]
    pieces += [ellipsoid_mesh(point, np.full(3, radius), np.eye(3)) for point in path]
    return merge_meshes(pieces)


def merge_meshes(pieces: list[Mesh]) -> Mesh:
    vertices, triangles, offset = [], [], 0
    for piece_vertices, piece_triangles in pieces:
        vertices.append(piece_vertices)
        triangles.append(piece_triangles + offset)
        offset += len(piece_vertices)
    return np.vstack(vertices), np.vstack(triangles)


def mesh_trace(mesh: Mesh, color: str, opacity: float, name: str) -> go.Mesh3d:
    vertices, triangles = mesh
    return go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=triangles[:, 0],
        j=triangles[:, 1],
        k=triangles[:, 2],
        color=color,
        opacity=opacity,
        name=name,
        hoverinfo="name",
        flatshading=False,
    )


def arena_trace(box_min, box_max) -> go.Scatter3d:
    """The 12 edges of the arena box."""
    corners = np.array(
        [
            [x, y, z]
            for x in (box_min[0], box_max[0])
            for y in (box_min[1], box_max[1])
            for z in (box_min[2], box_max[2])
        ]
    )
    points = []
    for first in range(8):
        for second in range(first + 1, 8):
            if np.sum(corners[first] != corners[second]) == 1:  # corners joined by an edge
                points += [corners[first], corners[second], [None] * 3]
    points = np.array(points, dtype=object)
    return go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode="lines",
        line={"color": "black", "width": 3},
        name="arena",
        hoverinfo="skip",
    )


def scenario_traces(scenario, path, drone_radius, success_radius, box_min, box_max) -> list:
    """Obstacles, drone-wide path, straight line, start and goal of one scenario."""
    obstacles = scenario.obstacles
    pieces = [
        ellipsoid_mesh(
            obstacles.centers[slot], obstacles.semi_axes[slot], obstacles.rotations[slot]
        )
        for slot in np.flatnonzero(obstacles.active)
    ]
    traces = []
    if pieces:
        vertices, triangles = merge_meshes(pieces)
        vertices = np.clip(vertices, box_min, box_max)  # cut the poles at the floor and ceiling
        traces.append(mesh_trace((vertices, triangles), "gray", 0.55, "obstacles"))

    start, goal = scenario.start_position, scenario.goal
    traces += [
        mesh_trace(tube_mesh(path, drone_radius), "royalblue", 0.6, "shortest path (drone width)"),
        mesh_trace(
            ellipsoid_mesh(goal, np.full(3, success_radius), np.eye(3)), "red", 0.35, "goal sphere"
        ),
        go.Scatter3d(
            x=[start[0], goal[0]],
            y=[start[1], goal[1]],
            z=[start[2], goal[2]],
            mode="lines",
            line={"color": "gray", "width": 2, "dash": "dot"},
            name="straight line",
            hoverinfo="skip",
        ),
        go.Scatter3d(
            x=[start[0]],
            y=[start[1]],
            z=[start[2]],
            mode="markers",
            marker={"size": 6, "color": "green"},
            name="start",
        ),
        go.Scatter3d(
            x=[goal[0]],
            y=[goal[1]],
            z=[goal[2]],
            mode="markers",
            marker={"size": 6, "color": "red", "symbol": "diamond"},
            name="goal",
        ),
    ]
    return traces


def flown_trace(start, positions, outcome: str) -> go.Scatter3d:
    """The trajectory the drone flew, colored by how the episode ended."""
    points = np.vstack([start, positions])
    return go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode="lines",
        line={"color": OUTCOME_COLORS[outcome], "width": 6},
        name=f"flown ({outcome.replace('_', ' ')})",
    )


def describe(scenario, count: int) -> str:
    return (
        f"{count} obstacles · tortuosity {scenario.tortuosity:.3f} · "
        f"narrowest passage {scenario.narrowest_passage:.2f} m · "
        f"angle over length {scenario.angle_over_length:.2f} 1/m · "
        f"shortest path {scenario.shortest_path_length:.2f} m"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bank", type=Path)
    parser.add_argument("--obstacles", type=int, default=10, help="curriculum level, by count")
    parser.add_argument("--measure", choices=DIFFICULTY_MEASURES, default="narrowest_passage")
    parser.add_argument("--decile", type=int, choices=range(1, 11), default=10, help="10 = hardest")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/plots/rooms.html"))
    parser.add_argument("--results", type=Path, help="folder written by scripts/evaluate.py")
    parser.add_argument("--outcome", choices=OUTCOMES, help="needs --results")
    arguments = parser.parse_args()
    if arguments.outcome and not arguments.results:
        parser.error("--outcome needs --results")

    bank, metadata = load_bank(arguments.bank)
    config = OmegaConf.create(metadata["config"])
    box_min, box_max = np.array(config.arena.box_min), np.array(config.arena.box_max)
    grid = make_grid(box_min, box_max, config.grid_resolution)
    level = list(config.task.scenarios.obstacle_counts).index(arguments.obstacles)
    rng = np.random.default_rng(arguments.seed)

    flights = None
    if arguments.results:
        flights = np.load(arguments.results / "trajectories.npz")
        if str(flights["bank"]) != str(arguments.bank.resolve()):
            parser.error(f"{arguments.results} was evaluated on {flights['bank']}")
    if arguments.outcome:
        wanted = OUTCOMES.index(arguments.outcome)
        candidates = np.flatnonzero((bank.level == level) & (flights["outcome"] == wanted))
        count = min(arguments.count, len(candidates))
        chosen = np.sort(rng.choice(candidates, size=count, replace=False))
    else:
        chosen = select_by_difficulty(
            bank, level, arguments.measure, arguments.decile, arguments.count, rng
        )
    if len(chosen) == 0:
        parser.error("no scenario matches")

    figure = go.Figure([arena_trace(box_min, box_max)])
    traces_per_scenario, titles = [], []
    for index in chosen:
        scenario = scenario_at(bank, index)
        path = check_scenario(
            grid,
            scenario.start_position,
            scenario.goal,
            scenario.obstacles,
            config.drone.collision_radius,
        ).path
        traces = scenario_traces(
            scenario,
            path,
            config.drone.collision_radius,
            config.task.success_radius,
            box_min,
            box_max,
        )
        title = f"Scenario {index}: {describe(scenario, arguments.obstacles)}"
        if flights is not None:
            outcome = OUTCOMES[int(flights["outcome"][index])]
            flown = flights["trajectory"][: flights["episode_steps"][index], index]
            traces.append(flown_trace(scenario.start_position, flown, outcome))
            title += f" · {outcome.replace('_', ' ')}"
        figure.add_traces(traces)
        traces_per_scenario.append(len(traces))
        titles.append(title)

    # One menu entry per scenario: it shows the arena plus that scenario's traces.
    buttons = []
    for number, title in enumerate(titles):
        visible = [True]
        for other, count in enumerate(traces_per_scenario):
            visible += [other == number] * count
        buttons.append(
            {
                "label": f"Scenario {chosen[number]}",
                "method": "update",
                "args": [{"visible": visible}, {"title.text": title}],
            }
        )
    figure.update_layout(
        updatemenus=[{"buttons": buttons, "x": 0.0, "y": 1.0, "xanchor": "left"}],
        title={"text": titles[0], "font": {"size": 13}},
        scene={
            "aspectmode": "data",
            "xaxis_title": "x (m)",
            "yaxis_title": "y (m)",
            "zaxis_title": "z (m)",
        },
        legend={"x": 0.0, "y": 0.9},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
    )
    figure.update_traces(visible=False)
    for trace in figure.data[: 1 + traces_per_scenario[0]]:
        trace.visible = True

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(arguments.output, include_plotlyjs=True)
    print(f"{len(chosen)} scenarios with {arguments.obstacles} obstacles: {arguments.output}")


if __name__ == "__main__":
    main()
