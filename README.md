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
| `tests/` | pytest suite |
| `docs/` | design and implementation plan |

The rest of the layout (task, environment, PPO, scripts, configs) is described in the design and is
added step by step.
