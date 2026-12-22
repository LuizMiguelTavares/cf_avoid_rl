# cf_avoid_rl design

Decisions made before implementation. Each section states **what** was decided and, in one line,
**why**. Items marked *(to confirm)* are proposals not yet agreed; the full list is in
[Open items](#16-open-items).

## 1. Goal and scope

- RL obstacle avoidance and trajectory planning for the **Crazyflie 2.1 Brushless**. The same
  algorithm will later move to a **larger drone** carrying an Ouster lidar.
- A **study** project: first hands-on contact with RL for planning. Expected output: a simple paper
  for a regional conference and a solid base for the next projects.
- Deliberately simplified: drone and obstacle poses are **perfectly known**; the policy sees the
  obstacles through a simulated, weightless Ouster lidar mounted on the Brushless (section 7).
  Only the Brushless is simulated.
- No fixed hypothesis yet; it should emerge from the first results and from reading.
- **Next step, prepared for now:** moving obstacles (section 6.4).

## 2. Principles

1. **Simplicity:** nothing is written "for the future". The one exception is moving obstacles, the
   confirmed next step.
2. **Readability:** full names, short and direct functions, one- or two-line docstrings. Optimize
   only where it buys real speed (`jit`, `lax.scan`). **Everything in English:** identifiers,
   comments, docstrings and documentation.
3. **Modularity:** the task does not depend on the simulator or on the drone; sensors, rewards and
   observation parts are swapped from the configuration. Other simulators (Isaac Lab), algorithms,
   sensors and drones must fit in without rewriting the rest.
4. **Rigor:** metrics and evaluation protocol are fixed before the experiments (Patterson et al.,
   2024).

## 3. Repository layout

```
cf_avoid_rl/
├── README.md
├── pyproject.toml, uv.lock
├── .github/workflows/ci.yaml   # lint and tests on every push (section 13)
├── configs/                    # Hydra
│   ├── train.yaml              # picks one option from each group
│   └── task/  drone/  arena/  sensor/  reward/  ppo/  experiment/
├── cf_avoid_rl/
│   ├── tasks/                  # THE TASK, simulator-agnostic
│   │   ├── obstacles.py        # ellipsoids: motion, collision, distance
│   │   ├── path_check.py       # is there a free path from start to goal? (section 8)
│   │   ├── observations.py     # observation parts (function registry)
│   │   ├── rewards.py          # reward terms (function registry)
│   │   └── terminations.py     # success, collision, out of arena
│   ├── sensors/
│   │   └── raycast.py          # analytic ray casting (ellipsoids, planes) and ray patterns
│   ├── envs/                   # CRAZYFLOW
│   │   ├── drone_env.py        # functional base env (adapted from crazyflow_experiments)
│   │   ├── obstacle_avoidance_env.py
│   │   └── wrappers.py         # only the ones we use
│   ├── agents/
│   │   └── ppo.py              # actor and critic networks, PPO update
│   └── training/
│       └── ppo_trainer.py      # rollout, GAE and training loop in JAX
├── scripts/                    # short entry points, the only code that uses Hydra
│   ├── generate_scenarios.py   # scenario banks for training and evaluation (section 8)
│   ├── train.py
│   ├── evaluate.py
│   └── export_policy.py
├── tests/
├── docs/design.md
├── scenarios/                  # not in git: generated scenario banks, reproducible from a seed
└── results/                    # not in git: checkpoints, CSVs, videos
```

Additions to the first approved layout: `sensors/` (the ray casting belongs neither to Crazyflow
nor to the task and will be reused in deploy and in other simulators), the `drone/` config group,
the path check with its scenario banks, and the CI workflow.

**External code:** the functional environment, PPO and wrappers come from
[crazyflow_experiments](https://github.com/learnsyslab/crazyflow_experiments) (MIT license,
LearnSysLab); copied files keep the copyright notice.

## 4. Simulator

| Item | Choice | Why |
|---|---|---|
| Simulator | Crazyflow, commit `d1291b0` | fast (JAX), thousands of drones in parallel |
| Drone | from the `drone/` group; first `cf21B_500` | the lab's Brushless |
| Dynamics | `first_principles` | `body_rate` control requires it |
| Simulation rate | 500 Hz | Crazyflow default |
| Policy rate | 100 Hz | same as the real control node |

Crazyflow is only an adapter in `envs/`: Isaac Lab will have its own adapter and its own RL later.

## 5. Drone

Everything that depends on the drone lives in `configs/drone/<name>.yaml`; no other file names the
drone.

| Field | `cf21B_500` |
|---|---|
| Crazyflow model | `cf21B_500` |
| Body-rate limits | ±3 rad/s roll and pitch, ±1.5 rad/s yaw (real yaw responds slower) |
| Collective acceleration | 8 to 18 m/s² (range where the real thrust curve is valid) |
| Collision radius | 0.1 m *(to confirm)* |
| Sim-to-real calibration | section 12 |

- Actions in rad/s and m/s² do not depend on mass, so the network interface stays the same across
  drones. A trained policy still has to be retrained for another drone, but no code changes.
- Only the Brushless is simulated. Adapting the code to the larger drone (its frame, its exact
  Ouster model) happens when we fly that drone.

## 6. The task

### 6.1 Action

`[wx, wy, wz, collective acceleration]` in the body frame (FLU), in rad/s and m/s².

- Same interface as the existing ROS 2 node; Kaufmann et al. (2022) show that collective thrust and
  body rates is the interface most robust to dynamics changes.
- The network outputs values in [−1, 1]. Body rates scale linearly to their limits. Thrust is
  piecewise linear with **0 = hover** (g), −1 = minimum, +1 = maximum, so an untrained policy hovers
  instead of climbing.

### 6.2 Observation (body frame)

| Part | Size | Note |
|---|---|---|
| Vector to goal | 3 | body frame |
| Linear velocity | 3 | body frame (from the Kalman filter on the real drone) |
| Rotation matrix | 9 | gives the gravity direction; avoids the quaternion double cover |
| Angular velocity | 3 | gyroscope |
| Ray distances | 256 | 32 × 8 rays, 3 m range, normalized as distance / range (section 7) |
| Previous action | 4 | smoother commands, helps with delay |

Total: 278 numbers. Each part is a function in `tasks/observations.py`; the YAML lists which ones
are used. Arena walls appear in the rays, not as separate distances.

### 6.3 Obstacles

- All obstacles are **ellipsoids**: center (3), semi-axes (3), rotation and **velocity** (3, zero
  for now).
- **Poles:** vertical semi-axis much larger than the room height; only lateral avoidance.
- **Floating:** spheres and deformed, rotated ellipsoids; the drone can pass over, under or around.
- **At most 10 per episode.** JAX needs fixed shapes, so the arrays always hold 10 obstacles plus an
  `active` mask; the curriculum changes how many are active without recompiling.
- **Collision:** the drone center is inside the ellipsoid inflated by the drone's collision radius
  (radius added to each semi-axis, closed-form test in the ellipsoid's normalized space).

### 6.4 Preparing for moving obstacles

Moving obstacles are the next step. Analytic obstacles are plain arrays, not MuJoCo geoms, so
moving them needs no mocap bodies.

Done now (almost free):

- Obstacles are part of each environment's **state**, never constants fixed at reset.
- The `Obstacles` type has a `velocity` field and every step calls `move_obstacles` (no effect while
  velocities are zero).
- Ray casting, collision and rewards always receive the obstacles of the current step.
- Scenario files store the motion together with the layout.

Left for later:

- Motion patterns as registered functions chosen in YAML (straight line with wall bounce, sine,
  crossing the path).
- One ray scan holds no velocity: stack the last 2 or 3 scans, or give obstacle velocities to the
  critic only.
- The path check (section 8) must account for motion.
- Hardware in the loop: the deploy repository reproduces the same virtual motion.

### 6.5 Arena, start and goal

- Arena = the lab's virtual wall: x ∈ [−2.5, 2.5], y ∈ [−1.7, 1.7], z ∈ [0.5, 2.5] m. Its size is a
  Hydra group (`arena/lab.yaml`), so larger arenas can be tried.
- Start near x = −2 and goal near x = +2 (a ~4 m crossing), with y and z sampled in a safe range
  *(ranges to confirm)*.
- **Success:** entering a sphere of radius **0.10 m** around the goal. On the real drone, the
  existing position controller then takes over and holds the goal.

### 6.6 Episode end

| Event | Type |
|---|---|
| Reached the goal | termination (success) |
| Hit an obstacle | termination (failure) |
| Left the arena (including too low) | termination (failure) |
| Exceeded 10 s | **time-limit truncation**: PPO bootstraps from the value of the last state |

The crazyflow_experiments PPO treats truncation as termination (`terminations | truncations` in the
GAE); ours fixes that (Patterson et al., 2024, section 7).

### 6.7 Reward

Each term is a short function with the same signature in `tasks/rewards.py`; the YAML lists terms
and weights. Adding a term = one function + one YAML line; removing = deleting the line. Each term
is logged separately in wandb.

Continuous terms are multiplied by the step duration `dt`, so their weights are **per second** and
do not change with the policy rate. The sum of continuous penalties over a whole episode must stay
well below the crash penalty; otherwise crashing early becomes a good strategy.

| Term | Form | Initial weight | Episode total |
|---|---|---|---|
| `progress` | previous distance to goal − current distance | 1 per meter | ~4 for a crossing |
| `goal_reached` | bonus on entering the goal sphere | +10 | once |
| `crash` | collision or leaving the arena | −10 | once |
| `obstacle_proximity` | 1 − clearance / margin, below the margin | −0.5 per second | ≤ 5 |
| `yaw_alignment` | exp(−\|yaw − flight direction\|) × horizontal speed (Song et al., 2023) | +0.1 per second | ~1.5 |
| `body_rate` | \|angular velocity\|² | −0.01 per second | ≤ 0.9 |
| `action_change` | \|action − previous action\|² | −0.01 per second | small |

- **Proximity margin:** 0.3 m, from the drone's collision sphere to the obstacle surface.
- **First training:** only `progress`, `goal_reached` and `crash`, to test the environment and PPO.
  The other terms are then added one at a time, which also serves as the paper's ablation.

### 6.8 Curriculum

Active obstacles go 0 → 2 → 4 → 6 → 8 → 10; the level goes up when the success rate passes 80%
*(averaging window to confirm)*. The function-registry pattern applies here too.

## 7. Sensor: analytic ray casting

- Written by us in pure JAX, without MuJoCo: ray-ellipsoid intersection (a quadratic in the
  ellipsoid's normalized space) and ray-plane intersection (walls, floor and ceiling).
- **Why not Crazyflow's sensor:** `crazyflow/sim/sensors/depth.py` uses `mjx.ray` (same precision,
  also analytic), but geom sizes are shared by all parallel worlds, there is only a pinhole camera
  with a fixed 45° vertical field of view, and every reading needs a MuJoCo sync. Crazyflow has no
  stereo camera.
- **Modeled on an Ouster OS0**, weightless, mounted on the Brushless: 360° horizontal, ±45°
  vertical. The larger drone carries an Ouster of unconfirmed model, so the same observation can be
  built there later; an OS1 (±22.5°) or OS2 (±11.25°) is a change in the sensor YAML.
- **Ray patterns** (Hydra group `sensor/`):
  1. `omni`: 32 azimuths × 8 elevation rings evenly spaced in ±45° = 256 rays, 3 m range.
  2. `depth_camera`: forward camera with configurable field of view and resolution, for later.
- On the real drone, the point cloud is reduced to the same 32 × 8 grid by taking the minimum
  distance in each sector. Whether the simulator should also cast several rays per sector and take
  the minimum (matches the real pipeline and does not miss thin obstacles between rays) is open.
- Distances are clipped to the range and normalized as distance / range, in [0, 1] (1 = nothing
  within range).
- Real-sensor effects for later: noise and minimum range.
- **Test:** compare our ray casting with MuJoCo's (`mj_ray`, the float64 C version of `mjx.ray`)
  on the same ellipsoids.
- **Many obstacles (later):** cost grows with the obstacle count (4096 drones, 16 rays per sector:
  1.6 ms with 10 obstacles, 9.4 ms with 50). For large arenas, cast rays only against the K
  obstacles that may be nearest, ranked by a lower bound on the distance to each ellipsoid's surface
  (works for poles too); nearest 10 of 100 costs the same as 10. Count how often more than K
  obstacles are within range. Not needed while the arena holds 10 obstacles.

## 8. Path check and scenario banks

Every scenario used for training or evaluation must have a free path from start to goal.

- **Method:** voxel grid of the arena; a voxel is blocked if it lies inside an obstacle inflated by
  the drone's collision radius (plus half a voxel, to stay conservative); a breadth-first search
  from the start voxel must reach the goal voxel. Grid resolution *(to confirm, ~0.05 m)*.
- Written in NumPy/SciPy and run **once, offline**, in `tasks/path_check.py`: plain and easy to
  test.
- **Scenario banks:** `scripts/generate_scenarios.py` samples layouts (obstacles, start, goal) for
  each curriculum level, keeps only those with a path, and saves them in `scenarios/`, reproducible
  from a seed. At reset the environment only draws an index into the bank.
- **Why a bank instead of checking at reset:** inside the jitted `scan` under `vmap`, the reset
  branch is computed at every step for every environment (`cond` becomes `select`), so a grid search
  at reset would run at every step.
- The search also gives the **shortest feasible path length** of each scenario, used by the path
  efficiency metric (section 11).
- The evaluation set is a separate bank with another seed (section 11).
- Bank size per level *(to confirm, ~100k)*.

## 9. Learning (PPO in JAX)

- PPO copied and adapted from crazyflow_experiments: the **whole training compiled** in one
  `lax.scan`.
- The `scan` runs **in chunks** (e.g. 50 iterations) with logging between chunks, to follow training
  live.
- **Several seeds in parallel** with `jax.vmap` over the training function.
- **Networks:** separate actor and critic MLPs, [256, 256], tanh activation, observation
  normalization by running mean and standard deviation (exported with the weights), last actor layer
  initialized with small weights (Andrychowicz et al., 2021).

## 10. Configuration (Hydra, restrained use)

- YAML groups: `task/`, `drone/`, `arena/`, `sensor/`, `reward/`, `ppo/`, `experiment/`.
- Dataclasses as schema (*structured configs*): a wrong name or type is an error.
- `version_base="1.3"`, **no `instantiate`/`_target_`**.
- Hydra **only in `scripts/`**; the rest of the code receives plain frozen dataclasses.
- wandb sweeps use `${args_no_hyphens}` in the command.

## 11. Logging and evaluation

- **wandb** to follow training; **CSV in `results/`** always, as the permanent record and the source
  of the paper's figures.
- X axis = environment steps.
- **Separate seeds** for the agent (network, action sampling) and the environment.
- **Number of seeds:** 3 to 5 during development (not enough for conclusions); **10** for the
  paper's comparisons; 30 when two methods are close.
- **Fixed evaluation set:** 500 scenarios from a separate bank (section 8), shared by every method
  and run (paired comparisons).
- **Metrics fixed upfront:** success rate, collision rate, minimum clearance to obstacles, time to
  goal, **path efficiency** (shortest feasible path length / flown path length), and each reward
  term. Return is not comparable across reward versions; the metrics are.
- Bootstrap confidence intervals and tolerance intervals; no standard error.
- **Baselines:** the tuned MPPI from crazyflow_experiments and a trivial straight-line flight to the
  goal.
- On the real drone, report **all** flights, failures included.

## 12. Sim to real

- The real drone runs the **PID in body-rate mode**, with the yaw rate going straight to the rate
  loop (firmware modification).
- Crazyflow's `body_rate` mode imitates the Mellinger controller, with attitude terms that level the
  drone: set `kR` and `ki_m` to zero for pure rate tracking, like the real drone.
- Calibrate only what dominates the behavior: rate-loop response per axis (delay and time
  constant), thrust curve and maximum, mass, and total command delay.
- Randomize around these values (±10 to 20%) and add observation noise.
- **When:** after a first training on the default model, before flying the real drone.
- **Validation:** replay in Crazyflow the commands logged in `flight_assignment_dcq` flights and
  compare angular velocity and acceleration with the measurements.

## 13. Tests and CI

- **pytest on CPU**, only where a bug can go unnoticed: ray casting vs `mjx.ray`; collision; world ↔
  body frame conversions; sign of each reward term; action scaling (0 = hover); GAE with time-limit
  bootstrap against a hand-computed example; `reset` and `step` under `jit` and `vmap` (shapes, no
  NaN); determinism (same seed, same rollout); path check on hand-made layouts; export round trip.
- Training performance is an experiment, not a test. A two-iteration training run is marked `slow`
  and runs only locally.
- **CI:** a GitHub Actions workflow on every push runs `uv sync`, `ruff check`,
  `ruff format --check` and `pytest -m "not slow"` on a clean machine. No pre-commit hooks.

## 14. Export and deploy

- Training and deploy in **separate repositories**; no ROS here.
- `export_policy.py` writes a folder with `weights.npz` (including observation normalization),
  `policy.yaml` (architecture, observation order and units, action scaling, rate, drone, commit) and
  test cases. ONNX or a C header can be derived from the `.npz` if needed.
- The Flax checkpoint stays here, to resume training.
- **Observation in deploy:** the deploy repository reimplements the observation assembly and the ray
  casting in NumPy (~100 lines). The exported test cases start from the **raw state** (drone state,
  goal, obstacles, previous action) and carry the expected observation and the expected action; the
  deploy tests check each stage. This catches order, frame and unit errors, the most common sim-to-
  real bug.
- Rejected: importing `cf_avoid_rl` in deploy (brings JAX, Crazyflow and MuJoCo into the ROS
  environment) and a shared NumPy package (a third package, and code written for both NumPy and JAX
  is harder to read).
- **Hardware in the loop:** real drone in OptiTrack (state from the `crazyflie_estimation` Kalman
  filter) with virtual obstacles.

## 15. Current code

The environment from the first commit (`ObstacleAvoidanceEnv` on the crazyflow library's
`DroneEnv`, with cylinders and obstacle centers in the observation) **will be replaced**: it cannot
be trained inside a `lax.scan` and does not follow these decisions.

## 16. Open items

- One ray per sector, or the minimum over several rays per sector.
- Collision radius of the Brushless (0.1 m proposed).
- Start and goal sampling ranges; ellipsoid size ranges.
- Path-check grid resolution; bank size per level.
- Curriculum averaging window.
- MPPI tuning.
- Where the statistical analysis scripts live.

## 17. References

- Patterson, Neumann, White and White. *Empirical Design in Reinforcement Learning*. JMLR, 2024.
- Song, Shi, Penicka and Scaramuzza. *Learning Perception-Aware Agile Flight in Cluttered
  Environments*. ICRA, 2023. [arXiv:2210.01841](https://arxiv.org/abs/2210.01841)
- Kaufmann, Bauersfeld and Scaramuzza. *A Benchmark Comparison of Learned Control Policies for
  Agile Quadrotor Flight*. ICRA, 2022. [arXiv:2202.10796](https://arxiv.org/abs/2202.10796)
- Andrychowicz et al. *What Matters in On-Policy Reinforcement Learning? A Large-Scale Empirical
  Study*. ICLR, 2021. [arXiv:2006.05990](https://arxiv.org/abs/2006.05990)
- Huang et al. *Collision Avoidance and Navigation for a Quadrotor Swarm Using End-to-end Deep
  Reinforcement Learning*. ICRA, 2024. [arXiv:2309.13285](https://arxiv.org/abs/2309.13285)
- Kulkarni and Alexis. *Reinforcement Learning for Collision-free Flight Exploiting Deep Collision
  Encoding*. ICRA, 2024. [arXiv:2402.03947](https://arxiv.org/abs/2402.03947)
- Molchanov et al. *Sim-to-(Multi)-Real: Transfer of Low-Level Robust Control Policies to Multiple
  Quadrotors*. IROS, 2019. [arXiv:1903.04628](https://arxiv.org/abs/1903.04628)
- Eschmann, Albani and Loianno. *Learning to Fly in Seconds*. RA-L, 2024.
  [arXiv:2311.13081](https://arxiv.org/abs/2311.13081)
- Engstrom et al. *Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO*.
  ICLR, 2020.
