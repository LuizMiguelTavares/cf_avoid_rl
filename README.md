# cf_avoid_rl

[![CI](https://github.com/LuizMiguelTavares/cf_avoid_rl/actions/workflows/ci.yaml/badge.svg)](https://github.com/LuizMiguelTavares/cf_avoid_rl/actions/workflows/ci.yaml)

Obstacle avoidance and trajectory planning for the Crazyflie 2.1 Brushless with reinforcement
learning. Policies are trained in [Crazyflow](https://github.com/learnsyslab/crazyflow) (JAX,
thousands of drones in parallel on one GPU) and flown in the lab with OptiTrack.

The policy commands body rates and collective thrust, and sees the obstacles through a simulated
Ouster-like lidar (analytic ray casting against ellipsoids).

- [docs/design.md](docs/design.md): the decisions and their reasons.
- [docs/implementation_plan.md](docs/implementation_plan.md): the order in which they are built.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync               # CPU only
uv sync --extra gpu   # JAX with CUDA 12, for training
```

## Scenarios

Training and evaluation rooms are generated once and saved in `scenarios/` (not in git; the script
recreates them identically). Every room has a certified free path for the drone and difficulty
measures.

```bash
uv run python scripts/generate_scenarios.py                       # full banks, ~20 min
uv run python scripts/generate_scenarios.py train_per_level=500 output_dir=scenarios/small
uv run python scripts/view_scenarios.py scenarios/small/train.npz \
    --obstacles 10 --measure narrowest_passage --decile 10        # 3D page in results/plots/
```

## Evaluation

Every evaluation scenario is flown once, all at the same time; the results are written to
`results/evaluation/<policy>/`.

```bash
uv run python scripts/evaluate.py policy=straight_line
uv run python scripts/view_scenarios.py scenarios/evaluation.npz \
    --results results/evaluation/straight_line --obstacles 6 --outcome collided
```

## Training

Several seeds train in parallel; each run gets a folder in `results/runs/`.

```bash
uv run python scripts/train.py experiment.name=curriculum   # curriculum from 0 to 10 obstacles
uv run python scripts/train.py experiment.resume=results/runs/<run folder>  # continue a run
# A new run that starts from another run's networks (add experiment.reset_action_std=true to explore again)
uv run python scripts/train.py experiment.name=from_curriculum experiment.level=2 \
    experiment.initialize_from=results/runs/<run folder>
```

Metrics go live to wandb (log in once with `uv run wandb login`; see the project `cf_avoid_rl`,
grouped by experiment name). Without a connection use `experiment.wandb_mode=offline` and upload
later with `uv run wandb sync results/runs/<run folder>/wandb/offline-run-*`.

## Checks

The same checks run in CI on every push.

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not slow"
```

## Layout

| Path | Content |
|---|---|
| `cf_avoid_rl/sensors/` | analytic ray casting (simulated lidar) |
| `cf_avoid_rl/tasks/` | obstacles, scenarios, path check, observation parts, terminations, rewards |
| `cf_avoid_rl/envs/` | the Crazyflie in Crazyflow and the obstacle avoidance environment |
| `cf_avoid_rl/agents/` | PPO: networks, observation normalization, loss |
| `cf_avoid_rl/training/` | PPO training loop, experiments with several seeds, logging |
| `cf_avoid_rl/baselines/` | hand-written policies (straight line to the goal) |
| `cf_avoid_rl/evaluation.py` | every evaluation scenario once, behavioural metrics |
| `cf_avoid_rl/geometry.py` | element-wise vector math shared by the sensor and the task |
| `cf_avoid_rl/config.py` | schemas of the configuration files |
| `configs/` | Hydra configuration (drone, arena, sensor, task, reward, PPO, experiment) |
| `scripts/` | generate, plot and view scenarios; train and evaluate policies |
| `tests/` | pytest suite |
| `docs/` | design and implementation plan |

The rest of the layout (curriculum, export) is described in the design and is added step
by step.
