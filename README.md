# crazyflie_rl_obstacles

Obstacle avoidance for the Crazyflie 2.1 Brushless with reinforcement learning, trained in
[Crazyflow](https://github.com/learnsyslab/crazyflow) (JAX, thousands of parallel environments)
and meant to fly in the lab with OptiTrack.

## Plan

1. **Simulation, known obstacles**: the policy observes the drone state, the goal and the relative
   position of each obstacle (in the lab both come from OptiTrack). ← *current stage*
2. Train with PPO on the GPU, evaluate against the MPPI baseline of
   `crazyflow_experiments/mppi_obstacles`.
3. Sim-to-real: same pipeline as `flight_assignment_dcq` (ROS 2, crazyflie_server, CrazySim first,
   then the real drone with obstacle poses from `/natnet_ros/...`).

## Setup

```bash
uv sync               # CPU
uv sync --extra gpu   # JAX with CUDA 12
```

## Usage

```bash
uv run pytest                                    # tests
uv run python scripts/smoke_test.py --num-envs 1024   # random actions, throughput
```

## Layout

| Path | Content |
|---|---|
| `crazyflie_rl_obstacles/envs/obstacle_avoidance_env.py` | `ObstacleAvoidanceEnv` (gym id `CrazyflieObstacleAvoidance-v0`) |
| `scripts/` | training, evaluation and utility scripts |
| `configs/` | experiment configs |
| `tests/` | pytest suite |

## Environment (v0)

- Drone `cf21B_500`, attitude control at 50 Hz, `so_rpy` dynamics.
- Start in x ∈ [-1.8, -1.5], goal in x ∈ [1.5, 1.8], `n_obstacles` vertical cylinders
  (r = 0.15 m) between them. Collision is analytic (horizontal distance to the cylinder axis).
- Episode ends on collision, ground contact or leaving the arena (reward -10).
- Reward (first draft): `exp(-d_goal) - 2 * max(0, margin - clearance)`.
