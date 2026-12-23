"""Evaluate a policy on a fixed set of scenarios: every scenario once, all at the same time.

Each environment flies its own scenario of the evaluation bank from the stored initial state, and
only its first episode counts. The results are the behavioural metrics fixed in the design
(docs/design.md, section 11), one row per scenario.
"""

import csv
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax import Array

from cf_avoid_rl.envs.obstacle_avoidance_env import ObstacleAvoidanceEnv
from cf_avoid_rl.tasks.scenarios import Scenario

OUTCOMES = ("reached_goal", "collided", "left_arena", "timed_out")


@struct.dataclass
class EpisodeResults:
    """How the first episode of every environment went, one row per scenario."""

    outcome: Array  # index into OUTCOMES
    episode_time: Array  # s
    path_efficiency: Array  # shortest path to the goal sphere / flown distance; NaN if not reached
    min_clearance: Array  # m
    flown_distance: Array  # m
    mean_yaw_error: Array  # rad, weighted by horizontal speed; NaN if the drone never moved
    rms_angular_velocity: Array  # rad/s
    rms_action_change: Array  # per step, in action units
    trajectory: Array  # (steps, scenarios, 3) position after every step, valid until episode_time


def run_evaluation(
    env: ObstacleAvoidanceEnv, policy: Callable[[Array], Array], key: Array
) -> EpisodeResults:
    """Fly every scenario of the environment's bank once; the bank holds one per environment.

    Traceable: compile it inside a bigger function, e.g. with the policy parameters as inputs.
    """
    if env.num_envs != len(env.bank.level):
        raise ValueError("Evaluation needs one environment per scenario of the bank")
    state, observation = env.reset_to(env.bank, key)
    nothing = jnp.zeros(env.num_envs)
    results = (jnp.full(env.num_envs, -1),) + (nothing,) * 7  # outcome, then the 7 metrics

    def step(carry, _):
        state, observation, finished, results = carry
        state, observation, _, terminated, truncated, info = env.step(state, policy(observation))
        ending = (terminated | truncated) & ~finished
        outcome = jnp.select(
            [info["reached_goal"], info["collided"], info["left_arena"]], [0, 1, 2], default=3
        )
        new = (
            outcome,
            info["episode_time"],
            info["path_efficiency"],
            info["min_clearance"],
            info["flown_distance"],
            info["mean_yaw_error"],
            info["rms_angular_velocity"],
            info["rms_action_change"],
        )
        results = jax.tree.map(lambda now, before: jnp.where(ending, now, before), new, results)
        return (state, observation, finished | ending, results), info["position"]

    carry = (state, observation, jnp.zeros(env.num_envs, dtype=bool), results)
    (_, _, _, results), trajectory = jax.lax.scan(step, carry, None, length=env.max_steps)
    return EpisodeResults(*results, trajectory=trajectory)


def evaluate(
    env: ObstacleAvoidanceEnv, policy: Callable[[Array], Array], key: Array
) -> EpisodeResults:
    """`run_evaluation`, compiled, with the results copied to the host."""
    return jax.device_get(jax.jit(lambda key: run_evaluation(env, policy, key))(key))


def scenario_table(results: EpisodeResults, bank: Scenario) -> list[dict]:
    """One row per scenario: its difficulty and how its episode went."""
    obstacles = np.asarray(bank.obstacles.active).sum(axis=1)
    rows = []
    for index in range(len(bank.level)):
        rows.append(
            {
                "scenario": index,
                "obstacles": int(obstacles[index]),
                "tortuosity": float(bank.tortuosity[index]),
                "narrowest_passage": float(bank.narrowest_passage[index]),
                "angle_over_length": float(bank.angle_over_length[index]),
                "straight_line_blocked": bool(bank.straight_line_blocked[index]),
                "shortest_path_length": float(bank.shortest_path_length[index]),
                "outcome": OUTCOMES[int(results.outcome[index])],
                "episode_time": float(results.episode_time[index]),
                "path_efficiency": float(results.path_efficiency[index]),
                "min_clearance": float(results.min_clearance[index]),
                "flown_distance": float(results.flown_distance[index]),
                "mean_yaw_error": float(results.mean_yaw_error[index]),
                "rms_angular_velocity": float(results.rms_angular_velocity[index]),
                "rms_action_change": float(results.rms_action_change[index]),
            }
        )
    return rows


def summary_by_obstacles(rows: list[dict]) -> list[dict]:
    """Rates and means of the metrics for each number of obstacles."""
    summary = []
    for count in sorted({row["obstacles"] for row in rows}):
        group = [row for row in rows if row["obstacles"] == count]
        reached = [row for row in group if row["outcome"] == "reached_goal"]
        yaw_errors = [row["mean_yaw_error"] for row in group if np.isfinite(row["mean_yaw_error"])]
        summary.append(
            {
                "obstacles": count,
                "scenarios": len(group),
                **{
                    f"{outcome}_rate": np.mean([row["outcome"] == outcome for row in group])
                    for outcome in OUTCOMES
                },
                "straight_line_free_rate": np.mean(
                    [not row["straight_line_blocked"] for row in group]
                ),
                "mean_time_to_goal": np.mean([row["episode_time"] for row in reached])
                if reached
                else np.nan,
                "mean_path_efficiency": np.mean([row["path_efficiency"] for row in reached])
                if reached
                else np.nan,
                "mean_min_clearance": np.mean([row["min_clearance"] for row in group]),
                # How the drone flies, over all episodes (a drone that never moved has no yaw
                # error)
                "mean_yaw_error": np.mean(yaw_errors) if yaw_errors else np.nan,
                "mean_rms_angular_velocity": np.mean(
                    [row["rms_angular_velocity"] for row in group]
                ),
                "mean_rms_action_change": np.mean([row["rms_action_change"] for row in group]),
            }
        )
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_evaluation(
    output_dir: Path, results: EpisodeResults, bank: Scenario, bank_path: Path, dt: float
) -> list[dict]:
    """Write episodes.csv, summary.csv and trajectories.npz; returns the summary rows.

    `scripts/view_scenarios.py --results output_dir` draws the flown trajectories.
    """
    rows = scenario_table(results, bank)
    summary = summary_by_obstacles(rows)
    write_csv(output_dir / "episodes.csv", rows)
    write_csv(output_dir / "summary.csv", summary)
    np.savez_compressed(
        output_dir / "trajectories.npz",
        trajectory=results.trajectory,
        episode_steps=np.round(results.episode_time / dt).astype(int),
        outcome=results.outcome,
        bank=str(bank_path.resolve()),
    )
    return summary
