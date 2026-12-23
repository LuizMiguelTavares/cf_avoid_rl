# Implementation plan

The order in which we build what [design.md](design.md) describes. Near steps are detailed; later
steps are kept short on purpose and get refined when we reach them.

## How we work

- One step at a time, on `main`.
- For each step:
  1. Claude describes the files and functions it will write.
  2. The user agrees or adjusts.
  3. Code and tests are written.
  4. The user reviews.
  5. One commit, or a few small ones.
- A step is finished only when its **Done when** check passes.
- Open items from the design are decided in the step that needs them (**Decides**).

## Phase 1: building blocks (no simulator, no RL)

### Step 1. Ray casting sensor

- `cf_avoid_rl/sensors/raycast.py`: ray-ellipsoid and ray-plane intersection; the `omni` pattern
  (32 azimuths × 8 rings in ±45°); a function that returns the 256 normalized distances for one drone
  pose, the obstacles and the arena.
- Takes plain arrays (centers, semi-axes, rotations, active mask), not task types, so deploy and
  other simulators can reuse it.
- **Decided:** 4 × 4 rays per sector, each sector reporting the nearest hit.
- **Tests:** hand-made cases (sphere straight ahead, wall at a known distance, nothing in range
  gives 1); comparison with MuJoCo's `mj_ray` on random ellipsoids.
- **Done when:** tests pass, and the cost of 4096 drones × 256 rays × 10 obstacles is measured.

### Step 2. Clean slate and CI

- Remove the first-commit environment, its test, its gym registration and `scripts/smoke_test.py`.
- README: short description and a link to the design.
- `.github/workflows/ci.yaml`: `uv sync`, `ruff check`, `ruff format --check`,
  `pytest -m "not slow"`.
- **Done when:** CI is green on GitHub.

### Step 3. Obstacles

- `cf_avoid_rl/tasks/obstacles.py`: the `Obstacles` type (center, semi-axes, rotation, velocity,
  active mask), `move_obstacles`, collision test with the drone radius, and the exact clearance
  (for the proximity reward and the minimum-clearance metric).
- **Decided:** exact clearance by bisection; collision = clearance ≤ 0; Brushless collision radius
  0.1 m; shared helpers in `cf_avoid_rl/geometry.py`.
- **Tests:** collision inside, outside and at the edge; clearance against a brute-force reference;
  `move_obstacles` with zero velocity changes nothing.
- **Done when:** tests pass.

### Step 4. Configuration, path check and scenario banks

- First Hydra configs (`drone/cf21B_500`, `arena/lab`, `sensor/omni`, `task/obstacle_avoidance`,
  `generate_scenarios.yaml`) and their dataclasses in `cf_avoid_rl/config.py`.
- `cf_avoid_rl/tasks/scenarios.py`: sampling of start, goal, initial drone state and obstacles; the
  `Scenario` type; saving and loading banks.
- `cf_avoid_rl/tasks/path_check.py`: voxel grid, connectivity, shortest path with line-of-sight
  shortening, and the difficulty measures.
- `scripts/generate_scenarios.py`: generates the training banks (20 000 per level) and the
  evaluation set (100 per level) in `scenarios/`, in parallel. Runs once.
- `scripts/view_scenarios.py` (interactive 3D, path as wide as the drone) and
  `scripts/plot_scenarios.py` (top and side views), both choosing scenarios by difficulty decile.
- **Decided:** start and goal near two different side walls (0.3 to 0.8 m), at least 2.5 m apart; initial state
  (any yaw, small tilt and velocities); half of the obstacles within 0.75 m of the start-goal line,
  half anywhere; 0.1 m grid; shortest path and difficulty measures stored for every scenario.
- **New dependencies:** hydra-core, scipy; plotly for development.
- **Tests:** the configuration files match their schemas; sampling respects its ranges; a wall of
  poles gives no path; a wall with a gap gives a path of the expected length and narrowest passage;
  an empty arena gives the straight line; bank save and load round trip.
- **Done when:** banks are saved and the plots of random scenarios look right.

## Phase 2: environment

### Step 5. Functional drone environment

- `cf_avoid_rl/envs/drone_env.py`, adapted from crazyflow_experiments (MIT notice kept):
  `cf21B_500`, `first_principles`, body-rate control, simulation at 500 Hz, policy at 100 Hz, action
  scaling with 0 = hover. Functions take and return Crazyflow's `SimData`; resets start the motors at
  hover speed.
- **Decided:** attitude leveling off (moved here from step 13): Crazyflow's Mellinger terms stopped
  steady roll commands, unlike the real drone.
- **Tests:** scan under `jit`; zero action hovers; roll and yaw rates are tracked; resets touch only
  the masked environments; same actions give the same flight; CPU and GPU agree.
- **Done when:** tests pass and the throughput (environment steps per second) is measured.

### Step 6. Obstacle avoidance environment

- `cf_avoid_rl/envs/obstacle_avoidance_env.py`: `reset` draws a scenario from the bank; `step` moves
  the obstacles, casts the rays, builds the observation, checks terminations and computes the reward.
- `tasks/observations.py` (6 parts, 278 numbers), `tasks/terminations.py` (success at 0.10 m,
  collision, out of arena, 10 s truncation), `tasks/rewards.py` with the first three terms
  (`progress`, `goal_reached`, `crash`, weights in `configs/reward/first_training.yaml`).
- **Decided:** finished episodes restart at once; no separate final observation (it tripled the
  step time): the GAE leaves truncated steps out. The info dict returns each reward term and the
  episode metrics (goal, collision, left arena, time, path efficiency, minimum clearance).
- **Tests:** observation size and frames for a known pose; each termination; reward signs; automatic
  reset of the finished environments only; truncation without termination; random flight in a scan.
- **Measured:** 1.9 ms per step for 4096 environments (2.2 million environment steps per second),
  most of it in the ray casting.
- **Done when:** tests pass and a random-action rollout runs inside `lax.scan`.

### Step 7. Straight-line baseline and evaluation

- `cf_avoid_rl/baselines/straight_line.py`: a simple controller that flies straight to the goal with
  the same action interface (body rates and thrust), computed from the observation alone.
- `cf_avoid_rl/evaluation.py` and `scripts/evaluate.py`: run any policy on the evaluation set, write
  the metrics (success, collision, minimum clearance, time to goal, path efficiency) to CSV and
  save the flown trajectories; `view_scenarios.py --results` draws them in 3D.
- **Decided:** the evaluation runner lives in the package (training will reuse it); the statistics
  across seeds come in step 15. The environment gained `reset_to` (given scenarios) and the
  observation layout (where each part sits).
- **Result:** 100% success without obstacles; with obstacles, success matches the share of free
  straight lines within 2 points. The whole evaluation takes 8 s.
- **Done when:** with 0 obstacles the straight-line controller reaches the goal in about 100% of the
  scenarios. This validates dynamics, action scaling, success and terminations before any RL. With
  obstacles, its numbers are the first baseline.

## Phase 3: learning

### Step 8. PPO

- `cf_avoid_rl/agents/ppo.py`: separate actor and critic, [256, 256], tanh, small last actor layer.
- `cf_avoid_rl/training/ppo_trainer.py`: rollout, GAE that leaves truncated steps out, and update, all in
  one `lax.scan`; observation normalization.
- **Tests:** GAE against a hand-computed example, with and without truncation; one update without
  NaN; determinism.
- **Done when:** with 0 obstacles the policy learns to reach the goal (success above 90% on the
  level-0 evaluation scenarios).
- **Result:** 91% after 157 million steps (3.6 minutes); path efficiency only 0.62 so far (no
  smoothness terms yet). Found: GPU runs are reproducible across processes only with
  `--xla_gpu_deterministic_ops=true` (about 30% slower), to decide in step 9.

### Step 9. Training script and logging

- `scripts/train.py` with Hydra; `ppo/` and `experiment/` groups; chunked `scan` with logging
  between chunks; wandb and CSV; several seeds with `vmap`; checkpoints in `results/`.
- **New dependency:** wandb.
- **Done when:** 3 seeds in parallel show up live in wandb, the CSV is written, and a training run
  resumes from a checkpoint.
- **Decided:** deterministic GPU kernels on by default; one wandb run per seed, grouped by
  experiment; separate agent and environment seeds; periodic evaluation on the fixed set.
- **Result:** 3 seeds without obstacles, 180 million steps each in 18 minutes, then resumed from the
  checkpoint to 200 million (live in wandb; metrics continue without gaps). Final success on the
  level-0 evaluation scenarios: 88%, 94% and 99%; the seeds differ a lot in time to goal (1.7 to
  4.4 s) and path efficiency (0.42 to 0.90), which is why the paper needs several seeds.

### Step 10. Curriculum and first real result

- Curriculum on the number of active obstacles (0 to 10), driven by the success rate
  (`cf_avoid_rl/training/curriculum.py`, compiled inside the training scan).
- **Decided:** moving average of the success rate (weight 0.2), threshold 80%, at least 5
  iterations per level; checkpoints keep each seed's level. Every run also saves its git commit.
  The first full run starts from scratch (one procedure for the paper).
- **Done when:** a trained policy is evaluated on the full evaluation set and compared with the
  straight-line baseline.

### Step 11. Remaining reward terms

- Add `obstacle_proximity`, `yaw_alignment`, `body_rate` and `action_change` one at a time; compare
  each with 3 to 5 seeds on the fixed metrics.
- **Done when:** the effect of each term is recorded (ablation table).

## Phase 4: toward the real drone

### Step 12. Export

- `scripts/export_policy.py`: `weights.npz`, `policy.yaml`, raw-state test cases.
- **Done when:** a plain NumPy forward pass reproduces the exported actions.

### Step 13. Sim to real

- Calibrate rate response, thrust, mass and delay from the flight logs (pure rate tracking is
  already on since step 5); replay test; domain randomization; retrain.

### Step 14. Deploy and hardware in the loop (other repository)

- ROS 2 node with the NumPy observation and ray casting, checked against the exported test cases;
  flights in OptiTrack with virtual obstacles.

## Phase 5: paper

### Step 15. Experiments

- Tune the MPPI baseline; 10 seeds; fixed evaluation set; bootstrap confidence intervals and
  tolerance intervals; figures; all real flights reported.

## After this project

- Moving obstacles ([design.md, section 6.4](design.md#64-preparing-for-moving-obstacles)).
