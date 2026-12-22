"""Generate the training and evaluation scenario banks, once.

    uv run python scripts/generate_scenarios.py
    uv run python scripts/generate_scenarios.py train_per_level=100 output_dir=scenarios/small

Each scenario is sampled from its own seed (bank seed, level, index), so growing a bank keeps the
scenarios it already had.
"""

import os

# Many worker processes run at once: keep JAX on the CPU (each worker gets one core).
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import hydra
import numpy as np
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from cf_avoid_rl.config import GenerateScenariosConfig
from cf_avoid_rl.tasks.path_check import Grid, check_scenario, make_grid
from cf_avoid_rl.tasks.scenarios import (
    Scenario,
    sample_initial_state,
    sample_obstacles,
    sample_start_and_goal,
    save_bank,
    stack_scenarios,
)

ConfigStore.instance().store(name="generate_scenarios_schema", node=GenerateScenariosConfig)


def generate_scenario(
    config: GenerateScenariosConfig, grid: Grid, seed: int, level: int, index: int
) -> Scenario:
    """Sample until the scenario has a free path from start to goal."""
    rng = np.random.default_rng([seed, level, index])
    arena, task = config.arena, config.task
    count = task.scenarios.obstacle_counts[level]
    while True:
        start, goal = sample_start_and_goal(rng, arena, task.scenarios)
        rotation, velocity, angular_velocity = sample_initial_state(rng, task.scenarios)
        obstacles = sample_obstacles(
            rng, count, task.max_obstacles, start, goal, arena, task.scenarios
        )
        result = check_scenario(grid, start, goal, obstacles, config.drone.collision_radius)
        if result.has_path:
            return Scenario(
                level=np.int32(level),
                start_position=start,
                start_rotation=rotation,
                start_velocity=velocity,
                start_angular_velocity=angular_velocity,
                goal=goal,
                obstacles=obstacles,
                shortest_path_length=result.shortest_path_length,
                straight_line_blocked=result.straight_line_blocked,
                tortuosity=result.tortuosity,
                narrowest_passage=result.narrowest_passage,
                angle_over_length=result.angle_over_length,
            )


# Each worker process builds the grid once and keeps it here.
worker_config: GenerateScenariosConfig | None = None
worker_grid: Grid | None = None


def start_worker(config: GenerateScenariosConfig, next_core) -> None:
    """Pin the worker to its own CPU core, then build the grid once.

    JAX starts a pool of threads in every process and ignores the XLA flags that used to limit it;
    without pinning, 32 workers fight over the cores and run several times slower.
    """
    global worker_config, worker_grid
    with next_core.get_lock():
        core = next_core.value % os.cpu_count()
        next_core.value += 1
    os.sched_setaffinity(0, {core})
    worker_config = config
    worker_grid = make_grid(config.arena.box_min, config.arena.box_max, config.grid_resolution)


def generate_in_worker(job: tuple[int, int, int]) -> Scenario:
    return generate_scenario(worker_config, worker_grid, *job)


def generate_bank(config: GenerateScenariosConfig, per_level: int, seed: int) -> Scenario:
    """All scenarios of one bank, in parallel over the CPU cores."""
    num_levels = len(config.task.scenarios.obstacle_counts)
    jobs = [(seed, level, index) for level in range(num_levels) for index in range(per_level)]
    workers = config.num_workers or os.cpu_count()
    context = get_context("spawn")
    next_core = context.Value("i", 0)
    with ProcessPoolExecutor(
        workers, mp_context=context, initializer=start_worker, initargs=(config, next_core)
    ) as pool:
        scenarios = []
        began = time.perf_counter()
        for scenario in pool.map(generate_in_worker, jobs, chunksize=16):
            scenarios.append(scenario)
            if len(scenarios) % per_level == 0:
                elapsed = time.perf_counter() - began
                print(f"  {len(scenarios)} of {len(jobs)} scenarios, {elapsed:.0f} s", flush=True)
    return stack_scenarios(scenarios)


def print_summary(name: str, bank: Scenario, obstacle_counts: list[int]) -> None:
    print(f"{name}: {len(bank.level)} scenarios")
    for level, count in enumerate(obstacle_counts):
        chosen = bank.level == level
        print(
            f"  {count:2d} obstacles: straight line blocked in "
            f"{np.mean(bank.straight_line_blocked[chosen]):.0%}, "
            f"mean tortuosity {np.mean(bank.tortuosity[chosen]):.3f}, "
            f"median narrowest passage {np.median(bank.narrowest_passage[chosen]):.2f} m, "
            f"mean angle over length {np.mean(bank.angle_over_length[chosen]):.2f} 1/m"
        )


@hydra.main(config_path="../configs", config_name="generate_scenarios", version_base="1.3")
def main(cfg) -> None:
    config: GenerateScenariosConfig = OmegaConf.to_object(cfg)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
    ).stdout.strip()

    for name, per_level, seed in (
        ("train", config.train_per_level, config.train_seed),
        ("evaluation", config.evaluation_per_level, config.evaluation_seed),
    ):
        began = time.perf_counter()
        bank = generate_bank(config, per_level, seed)
        path = Path(config.output_dir) / f"{name}.npz"
        metadata = {"config": OmegaConf.to_yaml(cfg), "seed": seed, "git_commit": commit}
        save_bank(path, bank, metadata)
        print_summary(name, bank, config.task.scenarios.obstacle_counts)
        print(f"  saved {path} in {time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
