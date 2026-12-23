"""Training records: always CSV files, and wandb when enabled (one wandb run per seed).

The CSV files are the permanent record and the source of the paper's figures; wandb is for
following the training live. The x axis is the number of environment steps of each seed.
"""

import csv
import json
from pathlib import Path

import wandb


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to a CSV file, writing the header when the file is new.

    Rows must have the file's columns: appended under another header, values would land in the
    wrong columns (as when a run is resumed with code that logs different metrics).
    """
    is_new = not path.exists()
    if not is_new:
        with open(path, newline="") as file:
            header = next(csv.reader(file))
        if header != list(rows[0]):
            raise ValueError(
                f"{path} has other columns than the new rows: was the run started with other code?"
            )
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


class TrainingLogger:
    """Writes metrics.csv and evaluations.csv in the run folder, and mirrors them to wandb."""

    def __init__(
        self,
        run_dir: Path,
        seed_names: list[str],
        group: str,
        config: dict,
        wandb_project: str,
        wandb_mode: str,
    ):
        self.run_dir = run_dir
        self.seed_names = seed_names
        self.wandb_runs = []
        if wandb_mode == "disabled":
            return
        # A resumed run continues the same wandb runs.
        ids_file = run_dir / "wandb_ids.json"
        ids = json.loads(ids_file.read_text()) if ids_file.exists() else {}
        for name in seed_names:
            run = wandb.init(
                project=wandb_project,
                group=group,
                name=f"{group}-{name}",
                id=ids.get(name),
                resume="allow",
                config=config,
                mode=wandb_mode,
                dir=run_dir,
                reinit="create_new",
            )
            ids[name] = run.id
            self.wandb_runs.append(run)
        ids_file.write_text(json.dumps(ids, indent=2))

    def log_training(self, seed: int, rows: list[dict]) -> None:
        """Training metrics of one seed, one row per iteration (with `environment_steps`)."""
        named_rows = [{"seed": self.seed_names[seed], **row} for row in rows]
        append_rows(self.run_dir / "metrics.csv", named_rows)
        if self.wandb_runs:
            for row in rows:
                self.wandb_runs[seed].log(
                    {f"train/{name}": value for name, value in row.items()},
                    step=row["environment_steps"],
                )

    def log_evaluation(self, seed: int, environment_steps: int, summary: list[dict]) -> None:
        """Evaluation summary of one seed, one row per number of obstacles."""
        rows = [
            {"seed": self.seed_names[seed], "environment_steps": environment_steps, **row}
            for row in summary
        ]
        append_rows(self.run_dir / "evaluations.csv", rows)
        if self.wandb_runs:
            values = {
                f"evaluation/{row['obstacles']}_obstacles/{name}": value
                for row in summary
                for name, value in row.items()
                if name not in ("obstacles", "scenarios")
            }
            self.wandb_runs[seed].log(values, step=environment_steps)

    def close(self) -> None:
        for run in self.wandb_runs:
            run.finish()
