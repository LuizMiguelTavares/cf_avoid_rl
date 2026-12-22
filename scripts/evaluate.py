"""Evaluate a policy on the fixed evaluation scenarios.

    uv run python scripts/evaluate.py policy=straight_line

Writes episodes.csv (one row per scenario), summary.csv (one row per number of obstacles) and
trajectories.npz (flown paths, for scripts/view_scenarios.py --results) to output_dir.
"""

import os

# The lab laptop's GPU is shared with the desktop: let JAX take memory as it needs it.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from pathlib import Path

import hydra
import jax
import numpy as np
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from cf_avoid_rl.baselines.straight_line import straight_line_policy
from cf_avoid_rl.config import EvaluateConfig
from cf_avoid_rl.envs.obstacle_avoidance_env import ObstacleAvoidanceEnv
from cf_avoid_rl.evaluation import evaluate, scenario_table, summary_by_obstacles, write_csv
from cf_avoid_rl.tasks.scenarios import load_bank

ConfigStore.instance().store(name="evaluate_schema", node=EvaluateConfig)

POLICIES = {"straight_line": straight_line_policy}


@hydra.main(config_path="../configs", config_name="evaluate", version_base="1.3")
def main(cfg) -> None:
    config: EvaluateConfig = OmegaConf.to_object(cfg)
    bank, _ = load_bank(Path(config.bank))
    env = ObstacleAvoidanceEnv(
        config.drone,
        config.arena,
        config.sensor,
        config.task,
        config.reward,
        bank,
        num_envs=len(bank.level),
        device=config.device,
    )
    policy = POLICIES[config.policy](env)
    results = evaluate(env, policy, jax.random.key(config.seed))

    output = Path(config.output_dir)
    rows = scenario_table(results, bank)
    summary = summary_by_obstacles(rows)
    write_csv(output / "episodes.csv", rows)
    write_csv(output / "summary.csv", summary)
    np.savez_compressed(
        output / "trajectories.npz",
        trajectory=results.trajectory,
        episode_steps=np.round(results.episode_time / env.dt).astype(int),
        outcome=results.outcome,
        bank=str(Path(config.bank).resolve()),
    )

    print(f"{config.policy} on {len(rows)} scenarios ({config.bank}):")
    print("obstacles | goal | collision | left arena | time out | free line | time | efficiency")
    for row in summary:
        print(
            f"{row['obstacles']:9d} | {row['reached_goal_rate']:4.0%} | {row['collided_rate']:9.0%} | "
            f"{row['left_arena_rate']:10.0%} | {row['timed_out_rate']:8.0%} | "
            f"{row['straight_line_free_rate']:9.0%} | {row['mean_time_to_goal']:4.1f} | "
            f"{row['mean_path_efficiency']:10.3f}"
        )
    print(f"saved to {output}/")


if __name__ == "__main__":
    main()
