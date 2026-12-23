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
│   ├── generate_scenarios.yaml # scenario banks (section 8)
│   ├── evaluate.yaml           # evaluation of a policy (section 11)
│   ├── train.yaml              # picks one option from each group
│   └── task/  drone/  arena/  sensor/  reward/  ppo/  experiment/
├── cf_avoid_rl/
│   ├── config.py               # dataclass schemas of the YAML files
│   ├── geometry.py             # element-wise vector math shared by the sensors and the task
│   ├── evaluation.py           # every evaluation scenario once, behavioural metrics (section 11)
│   ├── baselines/
│   │   └── straight_line.py    # fly straight to the goal, ignoring obstacles
│   ├── tasks/                  # THE TASK, simulator-agnostic
│   │   ├── obstacles.py        # ellipsoids: motion, collision, distance
│   │   ├── scenarios.py        # start, goal, initial state and obstacles; scenario banks
│   │   ├── path_check.py       # free path, shortest path, difficulty measures (section 8)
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
│   ├── plot_scenarios.py       # top and side views of scenarios, with their path
│   ├── view_scenarios.py       # interactive 3D view in the browser (Plotly)
│   ├── train.py
│   ├── evaluate.py
│   └── export_policy.py
├── tests/
├── docs/design.md
├── scenarios/                  # not in git: generated scenario banks, reproducible from a seed
├── results/                    # not in git: checkpoints, CSVs, videos
└── papers/                     # not in git: PDFs of the papers we cite
```

Additions to the first approved layout: `sensors/` (the ray casting belongs neither to Crazyflow
nor to the task and will be reused in deploy and in other simulators), the `drone/` config group,
the path check with its scenario banks, `config.py`, `geometry.py`, the CI workflow and `papers/`.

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
| Collision radius | 0.1 m (motors 5 cm from the center, plus propeller and guard) |
| Attitude leveling | off: pure body-rate tracking, like the real drone (section 12) |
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
- **Placement:** half poles, half floating. **Half of the obstacles lie near the straight line**
  from start to goal: anywhere along it, spread evenly within 0.75 m of it (sideways for poles, in
  any direction for floating ones). **The other half go anywhere in the arena**, so the whole room
  is used and the lidar sees clutter away from the path too. Every obstacle surface keeps at least
  0.5 m from the start and the goal. Poles: horizontal semi-axes 0.1 to 0.25 m, any yaw. Floating:
  semi-axes 0.15 to 0.5 m, any rotation. With 10 obstacles, the straight line is blocked in ~87% of
  the scenarios; more obstacles can be added if the rooms prove too easy.
- **At most 10 per episode.** JAX needs fixed shapes, so the arrays always hold 10 obstacles plus an
  `active` mask; the curriculum changes how many are active without recompiling.
- **Clearance:** exact distance from the drone center to the nearest active ellipsoid surface
  (found by bisection), minus the drone's collision radius. **Collision** = clearance ≤ 0. The
  same clearance drives the proximity reward and the minimum-clearance metric.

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
- The path check (section 8) must account for motion; difficulty of moving-obstacle scenarios can
  follow the survivability measures of Shi et al. (2024).
- Hardware in the loop: the deploy repository reproduces the same virtual motion.

### 6.5 Arena, start and goal

- Arena = the lab's virtual wall: x ∈ [−2.5, 2.5], y ∈ [−1.7, 1.7], z ∈ [0.5, 2.5] m. Its size is a
  Hydra group (`arena/lab.yaml`), so larger arenas can be tried.
- **Start and goal near the walls:** each lies 0.3 to 0.8 m from one of the four side walls (never
  closer than 0.3 m to any wall; the real drone is stopped at 0.2 m), at any height from 0.8 to
  2.2 m. They sit on **different walls** and at least **2.5 m apart**, so the drone always crosses
  the room: wall to opposite wall, or across a corner. About 58% of the crossings run mostly along
  x; the mean crossing is 3.4 m.
- **Initial drone state:** any yaw; roll and pitch up to ±0.1 rad; velocity up to ±0.3 m/s and
  angular velocity up to ±0.5 rad/s per axis (the real drone is handed over almost hovering). It is
  stored in the scenario, so every method starts each evaluation scenario from the same state.
- **Success:** entering a sphere of radius **0.10 m** around the goal. On the real drone, the
  existing position controller then takes over and holds the goal.

### 6.6 Episode end

| Event | Type |
|---|---|
| Reached the goal | termination (success) |
| Hit an obstacle | termination (failure) |
| Left the arena (including too low) | termination (failure) |
| Exceeded 10 s | **time-limit truncation**: not a failure, the episode is only cut |

A truncation must not be learned as a termination: the crazyflow_experiments PPO does that
(`terminations | truncations` in the GAE), and ours fixes it (Patterson et al., 2024, section 7).
Finished episodes restart at once, so the observation after a cut already belongs to the new
episode. As in Brax's PPO, the GAE therefore **leaves the truncated step out** and stops the
advantage there; the step before it bootstraps from the value of the last real observation. This
loses one transition per cut episode, while returning a separate final observation would cast the
rays twice and make each environment step about 3 times slower (5.5 ms instead of 1.9 ms for 4096
environments).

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

- **Proximity margin:** 0.3 m, from the drone's collision sphere to the obstacle surface
  (`proximity_margin` in the reward YAML).
- **First training:** only `progress`, `goal_reached` and `crash`, to test the environment and PPO.
  The other terms are then added one at a time, which also serves as the paper's ablation.
- **All seven terms are implemented** (`tasks/rewards.py`). The continuous ones, multiplied by `dt`:
  `obstacle_proximity` = clip(1 − clearance / margin, 0, 1); `yaw_alignment` = horizontal speed ×
  exp(−yaw error), where the yaw error is the angle between the heading and the horizontal
  direction of flight; `body_rate` = |ω|²; `action_change` = |aₜ − aₜ₋₁|², with aₜ₋₁ = 0 on the
  first step of an episode. Their weights are chosen per experiment in a reward YAML.

### 6.8 Curriculum

Active obstacles go 0 → 2 → 4 → 6 → 8 → 10, one level per seed (`training/curriculum.py`). After
every training iteration a moving average of the success rate is updated (weight 0.2 for the newest
iteration; each iteration ends hundreds of episodes). A seed moves up once the average reaches 80%
and it has spent at least 5 iterations at the level; the average then starts again. Levels never go
down. New episodes draw their scenarios at the new level while running ones finish, so the switch is
gradual. The agent does not observe the level; it only sees the obstacles through the rays.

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
  1. `omni`: 32 azimuth × 8 elevation sectors of 11.25° × 11.25° over 360° × ±45° = 256 readings,
     3 m range.
  2. `depth_camera`: forward camera with configurable field of view and resolution, for later.
- Each sector is sampled by **4 × 4 rays** and reports the nearest hit, so thin obstacles between
  sector centers are not missed (a 20 cm pole is seen at 3 m). On the real drone the point cloud is
  reduced the same way: the nearest point in each sector.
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

Every scenario used for training or evaluation must have a free path from start to goal. Scenarios
are generated **once**, with everything precomputed, and saved in banks.

- **Voxel grid** of the arena, 0.1 m. A voxel is free when its center is farther from every
  obstacle than the drone radius plus half the voxel diagonal (distances from `tasks/obstacles.py`,
  the same as the collision). The drone then fits anywhere inside a free voxel and can move between
  free neighbors (26 neighbors) without collision: a path found here is real. The price: passages
  narrower than ~0.37 m count as closed.
- **Path:** connectivity (SciPy `ndimage.label`), shortest voxel path (Dijkstra), then
  line-of-sight shortening, which removes the grid zigzag. A straight jump crossing only free voxels
  is surely free (fast test); otherwise the exact distances decide. When the straight line is free,
  the path is the straight line.
- **Stored with each scenario** (`tasks/path_check.py`):
  - the shortest path length, for the path efficiency metric (section 11);
  - difficulty measures beyond the number of obstacles:
    - *tortuosity*: shortest path length / straight-line distance (Perille et al., 2020);
    - *straight line blocked*: yes or no;
    - *narrowest passage*: the largest drone clearance that some route keeps everywhere, i.e. the
      tightest place the drone is forced through (close to the "characteristic dimension" of
      Perille et al., 2020);
    - *angle over length*: the sum of exp(turn / 30°) − 1 over the turns of the shortest path,
      divided by its length (Yu et al., 2024).
- **Difficulty level from 1 to 10 (later):** after the first results, find which measures predict
  failures and split the scenarios into 10 equal groups, as BARN learned its difficulty from the
  performance of real planners (Perille et al., 2020). Until then the level is the number of
  obstacles.
- **Banks:** `scripts/generate_scenarios.py` writes `scenarios/train.npz` (20 000 scenarios per
  curriculum level, 120 000 in all) and `scenarios/evaluation.npz` (100 per level, 600 in all),
  with the configuration and the git commit inside. Each scenario has its own seed (bank seed,
  level, index), so growing a bank keeps the scenarios it had. The files stay out of git; the script
  recreates them identically. The full generation takes about 20 minutes on the lab laptop (32 CPU
  threads).
- **Tuning the rooms:** generate small banks first (`train_per_level=500 output_dir=scenarios/small`,
  under a minute), look at `plot_scenarios.py` and the per-level summary the script prints, adjust
  the YAML, and generate the full banks only once the rooms look right.
- **Why a bank instead of checking at reset:** inside the jitted `scan` under `vmap`, the reset
  branch is computed at every step for every environment (`cond` becomes `select`), so a grid search
  at reset would run at every step.
- **Looking at the rooms:** `scripts/view_scenarios.py` writes an interactive 3D page (Plotly) with
  the obstacles and the shortest path drawn as a tube as wide as the drone, so it shows how close
  the drone must pass; `scripts/plot_scenarios.py` draws top and side views. Both pick scenarios by
  number of obstacles, difficulty measure and decile (10 = the hardest 10% of that level), which
  previews the planned difficulty levels.

## 9. Learning (PPO in JAX)

- PPO copied and adapted from crazyflow_experiments: the **whole training compiled** in one
  `lax.scan`.
- The `scan` runs **in chunks** (10 iterations, about 1.3 million steps per seed) with logging
  between chunks, to follow training live (`cf_avoid_rl/training/experiment.py`,
  `scripts/train.py`).
- **Several seeds in parallel** with `jax.vmap` over the training function. One seed of 4096
  environments already fills the laptop GPU, so three seeds take about three times as long; vmap
  keeps the seeds in exactly the same conditions.
- **Every run** gets a folder `results/runs/<name>_<date>/` with its `config.yaml`, `metrics.csv`
  (every iteration of every seed), `evaluations.csv`, the per-scenario results and flown
  trajectories of the last and final evaluations, and a checkpoint (networks, normalization,
  optimizer, iteration; the environments restart fresh). `experiment.resume=<folder>` continues it.
  A run resumed with code that logs other metrics stops with an error instead of mixing columns.
- **Starting from another run:** `experiment.initialize_from=<folder>` starts a *new* run from that
  run's networks and observation normalization (seed i from its seed i); optimizer, iteration and
  curriculum start fresh, and the level comes from `experiment.level`.
  `experiment.reset_action_std=true` also restarts the action standard deviation at
  `ppo.initial_action_std`, to explore again; otherwise the learned one is kept.
- **Training metrics** (`metrics.csv`, wandb `train/`): episode outcomes, reward terms, PPO losses,
  approximate KL, clipped fraction, explained variance, the action standard deviation (mean and
  one column per action entry), the curriculum level and `wall_time` (seconds since the run
  started, continued across resumes; the same value for the iterations of one chunk). The KL is
  Schulman's (r − 1) − log r computed from log r, so a ratio that rounds to 0 in float32 does not
  make it infinite.
- **Deterministic GPU kernels by default** (`experiment.deterministic`), for identical results in
  every process.
- **Networks:** separate actor and critic MLPs, [256, 256], tanh activation, observation
  normalization by running mean and standard deviation (exported with the weights), last actor layer
  initialized with small weights (Andrychowicz et al., 2021). The actor's mean goes through a tanh;
  its standard deviation is learned and does not depend on the observation.
- **Hyperparameters** (`configs/ppo/default.yaml`): 4096 environments × 32 steps per iteration,
  4 epochs × 8 minibatches, Adam 3·10⁻⁴ with gradients clipped at 0.5, clip 0.2, λ = 0.95 and
  γ = 0.995 (about 2 s ahead at 100 Hz).
- **First result:** without obstacles the policy reaches 91% of the level-0 evaluation goals after
  157 million steps (3.6 minutes). It first spends about 120 million steps learning to stabilize
  without leveling, then learns to fly to the goal within 30 million.
- **Reproducibility:** on the GPU, two processes with the same seed train differently (XLA picks
  kernels per process). `--xla_gpu_deterministic_ops=true` makes them identical, at about 30% of the
  training speed.

## 10. Configuration (Hydra, restrained use)

- YAML groups: `task/`, `drone/`, `arena/`, `sensor/`, `reward/`, `ppo/`, `experiment/`.
- Dataclasses as schema (*structured configs*): a wrong name or type is an error.
- `version_base="1.3"`, **no `instantiate`/`_target_`**.
- Hydra **only in `scripts/`**; the rest of the code receives the plain dataclasses of
  `cf_avoid_rl/config.py` and does not modify them (Hydra cannot compose frozen dataclasses).
- wandb sweeps use `${args_no_hyphens}` in the command.

## 11. Logging and evaluation

- **wandb** to follow training live (one wandb run per seed, grouped by experiment name, on the
  CoreWeave Forge wandb server); **CSV in `results/`** always, as the permanent record and the source
  of the paper's figures.
- **Periodic evaluation** on the fixed evaluation set with each seed's deterministic policy (every
  25 million steps by default): the learning curves of the paper, kept apart from the training
  performance.
- X axis = environment steps.
- **Separate seeds** for the agent (network, action sampling) and the environment.
- **Number of seeds:** 3 to 5 during development (not enough for conclusions); **10** for the
  paper's comparisons; 30 when two methods are close.
- **Fixed evaluation set:** 600 scenarios, 100 per curriculum level, from a separate bank
  (section 8), shared by every method and run (paired comparisons). Results can be split by number
  of obstacles and by the difficulty measures.
- **How (`cf_avoid_rl/evaluation.py`, `scripts/evaluate.py`):** all 600 scenarios fly at once, one
  per environment, from their stored initial state; only the first episode of each counts. A policy
  is any function from observations to actions, so baselines and learned policies are evaluated the
  same way. Outputs: `episodes.csv` (one row per scenario, with its difficulty), `summary.csv` (per
  number of obstacles) and the flown trajectories, which `view_scenarios.py --results` draws.
- **Metrics fixed upfront:** success rate, collision rate, minimum clearance to obstacles, time to
  goal, **path efficiency** (shortest path to the goal sphere, i.e. shortest path length minus the
  success radius, over the flown distance; also logged during training for successful episodes),
  and each reward term. Return is not comparable across reward versions; the metrics are.
- **Flight metrics**, one per new reward term, so each term is judged by what it should change:
  mean yaw error (rad, averaged with the horizontal speed as weight, so hovering does not count),
  RMS angular velocity (rad/s) and RMS action change per step. The minimum clearance already serves
  the proximity term. Per scenario in `episodes.csv`; averaged over all episodes of each number of
  obstacles in `summary.csv`.
- Bootstrap confidence intervals and tolerance intervals; no standard error.
- **Baselines:** the tuned MPPI from crazyflow_experiments and a straight-line flight to the goal
  that ignores the obstacles (`baselines/straight_line.py`). The straight line also checks the
  environment: without obstacles it reaches every goal (path efficiency 0.98), and with obstacles
  its success rate matches the share of scenarios with a free straight line within 2 points
  (13% vs 12% with 10 obstacles).
- On the real drone, report **all** flights, failures included.

## 12. Sim to real

- The real drone runs the **PID in body-rate mode**, with the yaw rate going straight to the rate
  loop (firmware modification).
- Crazyflow's `body_rate` mode imitates the Mellinger controller, with attitude terms that level the
  drone: a steady 0.9 rad/s roll command stops after 7.4°. Since step 5 these terms are off
  (`attitude_leveling: false`, `kR` and `ki_m` set to zero), so the simulated drone tracks body
  rates like the real one (0.90 rad/s held).
- Calibrate only what dominates the behavior: rate-loop response per axis (delay and time
  constant), thrust curve and maximum, mass, and total command delay.
- Randomize around these values (±10 to 20%) and add observation noise.
- **When:** after a first training on the default model, before flying the real drone.
- **Validation:** replay in Crazyflow the commands logged in `flight_assignment_dcq` flights and
  compare angular velocity and acceleration with the measurements.

## 13. Tests and CI

- **pytest on CPU**, only where a bug can go unnoticed: ray casting vs `mjx.ray`; collision; world ↔
  body frame conversions; sign of each reward term; action scaling (0 = hover); GAE with time-limit
  truncation against a hand-computed example; `reset` and `step` under `jit` and `vmap` (shapes, no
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

- Difficulty level from 1 to 10, from the stored measures (after the first results).
- MPPI tuning.
- Statistics for the paper across seeds (bootstrap, tolerance intervals): step 15.

## 17. References

- Patterson, Neumann, White and White. *Empirical Design in Reinforcement Learning*. JMLR, 2024.
- Perille, Truong, Xiao and Stone. *Benchmarking Metric Ground Navigation* (BARN). SSRR, 2020.
  [arXiv:2008.13315](https://arxiv.org/abs/2008.13315)
- Yu, Yu, Gao, Wu and Wang. *FlightBench: Benchmarking Learning-based Methods for Ego-vision-based
  Quadrotors Navigation*. 2024. [arXiv:2406.05687](https://arxiv.org/abs/2406.05687)
- Yu, de Croon and De Wagter. *AvoidBench: A High-Fidelity Vision-Based Obstacle Avoidance
  Benchmarking Suite for Multi-Rotors*. 2023. [arXiv:2301.07430](https://arxiv.org/abs/2301.07430)
- Shi, Chen, Serra Gómez, Wu and Alonso-Mora. *Evaluating Dynamic Environment Difficulty for
  Obstacle Avoidance Benchmarking*. 2024. [arXiv:2404.14848](https://arxiv.org/abs/2404.14848)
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
