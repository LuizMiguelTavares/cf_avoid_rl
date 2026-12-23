"""Configuration schemas: the YAML files in configs/ must match these dataclasses.

Hydra validates names and types against them; the library receives the filled dataclasses and does
not modify them (Hydra cannot compose frozen dataclasses).
"""

from dataclasses import dataclass


@dataclass
class DroneConfig:
    crazyflow_model: str
    collision_radius: float
    max_roll_pitch_rate: float
    max_yaw_rate: float
    min_collective_acceleration: float
    max_collective_acceleration: float
    attitude_leveling: bool


@dataclass
class ArenaConfig:
    box_min: list[float]
    box_max: list[float]


@dataclass
class SensorConfig:
    num_azimuth_sectors: int
    num_elevation_sectors: int
    max_elevation_deg: float
    rays_per_sector_side: int
    max_range: float


@dataclass
class ScenarioConfig:
    wall_margin: float
    edge_band: float
    min_start_goal_distance: float
    max_initial_tilt: float
    max_initial_velocity: float
    max_initial_angular_velocity: float
    obstacle_counts: list[int]
    pole_fraction: float
    pole_radius_range: list[float]
    pole_half_height: float
    floating_semi_axis_range: list[float]
    near_path_fraction: float
    placement_along_path: list[float]
    max_offset_from_path: float
    min_distance_to_start_and_goal: float


@dataclass
class TaskConfig:
    success_radius: float
    episode_duration: float
    max_obstacles: int
    policy_frequency: int
    simulation_frequency: int
    observation: list[str]
    scenarios: ScenarioConfig


@dataclass
class RewardConfig:
    weights: dict[str, float]  # term name (cf_avoid_rl/tasks/rewards.py) -> weight
    proximity_margin: float  # m, from the drone's sphere to an obstacle, for obstacle_proximity


@dataclass
class GenerateScenariosConfig:
    drone: DroneConfig
    arena: ArenaConfig
    task: TaskConfig
    output_dir: str
    grid_resolution: float
    train_per_level: int
    evaluation_per_level: int
    train_seed: int
    evaluation_seed: int
    num_workers: int


@dataclass
class EvaluateConfig:
    drone: DroneConfig
    arena: ArenaConfig
    sensor: SensorConfig
    task: TaskConfig
    reward: RewardConfig
    policy: str
    bank: str
    output_dir: str
    seed: int
    device: str


@dataclass
class PPOConfig:
    num_envs: int
    rollout_steps: int
    update_epochs: int
    num_minibatches: int
    learning_rate: float
    max_gradient_norm: float
    clip_ratio: float
    gamma: float
    gae_lambda: float
    value_coefficient: float
    entropy_coefficient: float
    initial_action_std: float
    hidden_sizes: list[int]


@dataclass
class ExperimentConfig:
    name: str
    agent_seeds: list[int]  # networks and action sampling, one training per entry
    environment_seeds: list[int]  # scenario draws, paired with agent_seeds by position
    total_steps: int  # environment steps per seed
    iterations_per_chunk: int  # compiled together; metrics are logged between chunks
    evaluation_every_steps: int
    level: int  # curriculum level the training starts at
    curriculum: bool  # move each seed up a level once it masters the current one
    curriculum_threshold: float  # moving average of the success rate that moves a seed up
    curriculum_smoothing: float  # weight of the newest iteration in that average
    curriculum_min_iterations: int  # iterations a seed stays at least at every level
    deterministic: bool  # identical results in every process, about 30% slower on the GPU
    device: str
    train_bank: str
    evaluation_bank: str
    wandb_project: str
    wandb_mode: str  # online, offline (sync later with `wandb sync`) or disabled
    resume: str | None  # folder of a run to continue from its last checkpoint
    initialize_from: str | None  # folder of another run: start from its networks (a new run)
    reset_action_std: bool  # with initialize_from: the action std starts at ppo.initial_action_std


@dataclass
class TrainConfig:
    drone: DroneConfig
    arena: ArenaConfig
    sensor: SensorConfig
    task: TaskConfig
    reward: RewardConfig
    ppo: PPOConfig
    experiment: ExperimentConfig
