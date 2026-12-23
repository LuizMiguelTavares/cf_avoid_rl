"""Train PPO on the obstacle avoidance task, several seeds in parallel.

    uv run python scripts/train.py experiment.name=level0 experiment.level=0
    uv run python scripts/train.py experiment.resume=results/runs/level0_2026-12-22_20-00-00

Each run writes config.yaml, metrics.csv, evaluations.csv, the evaluations and a checkpoint to
results/runs/<name>_<date>/; with experiment.wandb_mode=online it also logs to wandb.
"""

import os
import subprocess

# The lab laptop's GPU is shared with the desktop: let JAX take memory as it needs it.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from datetime import datetime
from pathlib import Path

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from cf_avoid_rl.config import TrainConfig
from cf_avoid_rl.training.experiment import run_experiment

ConfigStore.instance().store(name="train_schema", node=TrainConfig)


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg) -> None:
    config: TrainConfig = OmegaConf.to_object(cfg)
    if config.experiment.resume:
        run_dir = Path(config.experiment.resume)
    else:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = Path("results/runs") / f"{config.experiment.name}_{stamp}"
        run_dir.mkdir(parents=True)
        (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg))
        # The code version, so the run can be reproduced; a "+" marks uncommitted changes.
        commit = subprocess.run(
            ["git", "describe", "--always", "--dirty=+"],
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
        (run_dir / "git_commit.txt").write_text(commit + "\n")
    print(f"run folder: {run_dir}")
    run_experiment(config, run_dir)


if __name__ == "__main__":
    main()
