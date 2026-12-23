"""Obstacle avoidance in Crazyflow: fly from the start to the goal without hitting anything.

One instance runs `num_envs` environments together. `reset` and `step` are pure functions of the
state, so a whole rollout can be compiled into one `jax.lax.scan`. A finished episode restarts at
once in a new scenario drawn from the bank (automatic reset).

Always call them compiled (`jax.jit`): run operation by operation, the ray casting would build
arrays of hundreds of megabytes that the compiled version never stores.
"""

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.sim.data import SimData
from flax import struct
from jax import Array

from cf_avoid_rl.config import ArenaConfig, DroneConfig, RewardConfig, SensorConfig, TaskConfig
from cf_avoid_rl.envs.drone_env import DroneEnv
from cf_avoid_rl.sensors.raycast import cast_rays, omni_ray_directions
from cf_avoid_rl.tasks.observations import OBSERVATION_PARTS, DroneView
from cf_avoid_rl.tasks.obstacles import Obstacles, clearance, move_obstacles
from cf_avoid_rl.tasks.rewards import REWARD_TERMS, Transition, yaw_error
from cf_avoid_rl.tasks.scenarios import Scenario
from cf_avoid_rl.tasks.terminations import collided, left_arena, reached_goal


@struct.dataclass
class EnvState:
    """Everything that changes along the episodes, with one row per environment."""

    drone: SimData  # Crazyflow simulation data
    scenario: Scenario  # the scenario each environment is flying
    obstacles: Obstacles  # the obstacles now (they may move)
    previous_action: Array  # (N, 4) in [-1, 1]
    steps: Array  # (N,) policy steps since the episode started
    distance_to_goal: Array  # (N,) m, after the last step
    flown_distance: Array  # (N,) m since the episode started
    min_clearance: Array  # (N,) m, smallest clearance since the episode started
    # Sums over the steps of the episode, for the flight metrics:
    yaw_error_times_speed: Array  # (N,) rad·m/s: yaw error weighted by horizontal speed
    horizontal_speed_sum: Array  # (N,) m/s
    angular_velocity_squared_sum: Array  # (N,) rad²/s²
    action_change_squared_sum: Array  # (N,)
    level: Array  # () curriculum level of the scenarios drawn at resets
    key: Array  # random key for drawing scenarios


def where_started(started: Array, new, old):
    """Per environment: the `new` value where an episode starts, the `old` one elsewhere."""

    def choose(new_leaf, old_leaf):
        mask = started.reshape((-1,) + (1,) * (new_leaf.ndim - 1))
        return jnp.where(mask, new_leaf, old_leaf)

    return jax.tree.map(choose, new, old)


class ObstacleAvoidanceEnv:
    """The obstacle avoidance task for `num_envs` Crazyflies, with scenarios from a bank."""

    def __init__(
        self,
        drone: DroneConfig,
        arena: ArenaConfig,
        sensor: SensorConfig,
        task: TaskConfig,
        reward: RewardConfig,
        bank: Scenario,
        num_envs: int,
        device: str = "cpu",
    ):
        unknown_parts = set(task.observation) - OBSERVATION_PARTS.keys()
        unknown_terms = set(reward.weights) - REWARD_TERMS.keys()
        if unknown_parts or unknown_terms:
            raise ValueError(
                f"Unknown observation parts {unknown_parts} or rewards {unknown_terms}"
            )

        # Scenarios are drawn by level: the bank must hold equally many per level, in level order.
        levels = np.asarray(bank.level)
        self.num_levels = int(levels.max()) + 1
        self.scenarios_per_level = len(levels) // self.num_levels
        expected = np.repeat(np.arange(self.num_levels), self.scenarios_per_level)
        if not np.array_equal(levels, expected):
            raise ValueError("The bank must hold equally many scenarios per level, in level order")

        self.drone_env = DroneEnv(
            drone, num_envs, task.policy_frequency, task.simulation_frequency, device
        )
        self.bank = jax.tree.map(jnp.asarray, bank)
        self.num_envs = num_envs
        self.dt = 1.0 / task.policy_frequency
        self.max_steps = round(task.episode_duration * task.policy_frequency)
        self.success_radius = task.success_radius
        self.drone_radius = drone.collision_radius
        self.box_min, self.box_max = jnp.array(arena.box_min), jnp.array(arena.box_max)
        self.ray_directions = omni_ray_directions(
            sensor.num_azimuth_sectors,
            sensor.num_elevation_sectors,
            sensor.max_elevation_deg,
            sensor.rays_per_sector_side,
        )
        self.max_range = sensor.max_range
        self.observation_parts = [OBSERVATION_PARTS[name] for name in task.observation]
        self.observation_layout = self.measure_observation_layout(task.observation, sensor)
        self.observation_size = max(part.stop for part in self.observation_layout.values())
        self.reward_weights = dict(reward.weights)
        self.proximity_margin = reward.proximity_margin

    @staticmethod
    def measure_observation_layout(names: list[str], sensor: SensorConfig) -> dict[str, slice]:
        """Where each part sits in the observation, e.g. {"goal_vector": slice(0, 3), ...}."""
        sectors = sensor.num_azimuth_sectors * sensor.num_elevation_sectors
        view = DroneView(
            position=jnp.zeros(3),
            rotation=jnp.eye(3),
            velocity=jnp.zeros(3),
            angular_velocity=jnp.zeros(3),
            goal=jnp.zeros(3),
            rays=jnp.zeros(sectors),
            previous_action=jnp.zeros(4),
        )
        layout, start = {}, 0
        for name in names:
            size = OBSERVATION_PARTS[name](view).shape[0]
            layout[name] = slice(start, start + size)
            start += size
        return layout

    def reset(self, key: Array, level: int = 0) -> tuple[EnvState, Array]:
        """Start every environment in a random scenario of the given curriculum level."""
        key, draw_key = jax.random.split(key)
        return self.reset_to(self.draw_scenarios(draw_key, jnp.asarray(level)), key, level)

    def reset_to(self, scenario: Scenario, key: Array, level: int = 0) -> tuple[EnvState, Array]:
        """Start the environments in the given scenarios, one per environment.

        Later episodes draw random scenarios of `level` from the bank.
        """
        zeros = jnp.zeros(self.num_envs)
        state = EnvState(
            drone=self.drone_env.initial_data(),
            scenario=scenario,
            obstacles=scenario.obstacles,
            previous_action=jnp.zeros((self.num_envs, 4)),
            steps=jnp.zeros(self.num_envs, dtype=jnp.int32),
            distance_to_goal=zeros,
            flown_distance=zeros,
            min_clearance=zeros,
            yaw_error_times_speed=zeros,
            horizontal_speed_sum=zeros,
            angular_velocity_squared_sum=zeros,
            action_change_squared_sum=zeros,
            level=jnp.asarray(level),
            key=key,
        )
        state = self.start_episodes(state, jnp.ones(self.num_envs, dtype=bool), scenario)
        return state, self.observe(state)

    def step(
        self, state: EnvState, action: Array
    ) -> tuple[EnvState, Array, Array, Array, Array, dict]:
        """Advance every environment by one policy step.

        Returns the new state, the observation, the reward, `terminated` (goal, collision, left the
        arena), `truncated` (out of time) and an info dict. Finished episodes have already restarted,
        so their observation belongs to the new episode. The learner therefore leaves truncated
        steps out (see docs/design.md, section 6.6) instead of bootstrapping from them.
        """
        action = jnp.clip(action, -1.0, 1.0)
        previous_position = self.drone_env.drone_state(state.drone)[0]
        drone = self.drone_env.step(state.drone, action)
        obstacles = move_obstacles(state.obstacles, self.dt)
        position, rotation, velocity, angular_velocity = self.drone_env.drone_state(drone)

        goal = state.scenario.goal
        clearances = jax.vmap(clearance, in_axes=(0, 0, None))(
            position, obstacles, self.drone_radius
        )
        reached = jax.vmap(reached_goal, in_axes=(0, 0, None))(position, goal, self.success_radius)
        hit = collided(clearances)
        left = jax.vmap(left_arena, in_axes=(0, None, None))(position, self.box_min, self.box_max)
        terminated = reached | hit | left
        steps = state.steps + 1
        truncated = (steps >= self.max_steps) & ~terminated

        distance = jnp.linalg.norm(goal - position, axis=-1)
        transition = Transition(
            previous_distance_to_goal=state.distance_to_goal,
            distance_to_goal=distance,
            reached_goal=reached,
            crashed=hit | left,
            clearance=clearances,
            rotation=rotation,
            velocity=velocity,
            angular_velocity=angular_velocity,
            action=action,
            previous_action=state.previous_action,
            dt=self.dt,
            proximity_margin=self.proximity_margin,
        )
        reward_terms = {
            name: weight * jax.vmap(REWARD_TERMS[name])(transition)
            for name, weight in self.reward_weights.items()
        }
        reward = sum(reward_terms.values())

        horizontal_speed = jnp.linalg.norm(velocity[:, :2], axis=-1)
        yaw_errors = jax.vmap(yaw_error)(rotation, velocity)
        state = state.replace(
            drone=drone,
            obstacles=obstacles,
            previous_action=action,
            steps=steps,
            distance_to_goal=distance,
            flown_distance=state.flown_distance
            + jnp.linalg.norm(position - previous_position, axis=-1),
            min_clearance=jnp.minimum(state.min_clearance, clearances),
            yaw_error_times_speed=state.yaw_error_times_speed + yaw_errors * horizontal_speed,
            horizontal_speed_sum=state.horizontal_speed_sum + horizontal_speed,
            angular_velocity_squared_sum=state.angular_velocity_squared_sum
            + jnp.sum(angular_velocity**2, axis=-1),
            action_change_squared_sum=state.action_change_squared_sum
            + jnp.sum((action - transition.previous_action) ** 2, axis=-1),
        )
        info = {
            "reward_terms": reward_terms,
            "reached_goal": reached,
            "collided": hit,
            "left_arena": left,
            "episode_time": steps * self.dt,
            # Shortest path to the success sphere (it ends the episode) over the flown distance.
            "path_efficiency": jnp.where(
                reached,
                (state.scenario.shortest_path_length - self.success_radius) / state.flown_distance,
                jnp.nan,
            ),
            "min_clearance": state.min_clearance,
            "flown_distance": state.flown_distance,
            # Flight metrics of the episode so far:
            # yaw error averaged with horizontal speed as weight, so hovering does not count
            "mean_yaw_error": state.yaw_error_times_speed / state.horizontal_speed_sum,
            "rms_angular_velocity": jnp.sqrt(state.angular_velocity_squared_sum / steps),
            "rms_action_change": jnp.sqrt(state.action_change_squared_sum / steps),
            "position": position,
        }

        key, draw_key = jax.random.split(state.key)
        new_scenario = self.draw_scenarios(draw_key, state.level)
        state = self.start_episodes(state.replace(key=key), terminated | truncated, new_scenario)
        return state, self.observe(state), reward, terminated, truncated, info

    def observe(self, state: EnvState) -> Array:
        """The observation of every environment, shape (num_envs, observation size)."""
        position, rotation, velocity, angular_velocity = self.drone_env.drone_state(state.drone)
        obstacles = state.obstacles
        rays = jax.vmap(cast_rays, in_axes=(0, 0, None, 0, 0, 0, 0, None, None, None))(
            position,
            rotation,
            self.ray_directions,
            obstacles.centers,
            obstacles.semi_axes,
            obstacles.rotations,
            obstacles.active,
            self.box_min,
            self.box_max,
            self.max_range,
        )
        views = DroneView(
            position=position,
            rotation=rotation,
            velocity=velocity,
            angular_velocity=angular_velocity,
            goal=state.scenario.goal,
            rays=rays,
            previous_action=state.previous_action,
        )

        def observe_one(view: DroneView) -> Array:
            return jnp.concatenate([part(view) for part in self.observation_parts])

        return jax.vmap(observe_one)(views)

    def draw_scenarios(self, key: Array, level: Array) -> Scenario:
        """One random scenario of the given level for every environment."""
        offsets = jax.random.randint(key, (self.num_envs,), 0, self.scenarios_per_level)
        indices = level * self.scenarios_per_level + offsets
        return jax.tree.map(lambda values: values[indices], self.bank)

    def start_episodes(self, state: EnvState, started: Array, new_scenario: Scenario) -> EnvState:
        """Restart the environments selected by `started` in their row of `new_scenario`."""
        scenario = where_started(started, new_scenario, state.scenario)
        drone = self.drone_env.reset(
            state.drone,
            started,
            scenario.start_position,
            scenario.start_rotation,
            scenario.start_velocity,
            scenario.start_angular_velocity,
        )
        start_distance = jnp.linalg.norm(scenario.goal - scenario.start_position, axis=-1)
        return state.replace(
            drone=drone,
            scenario=scenario,
            obstacles=where_started(started, scenario.obstacles, state.obstacles),
            previous_action=where_started(
                started, jnp.zeros_like(state.previous_action), state.previous_action
            ),
            steps=jnp.where(started, 0, state.steps),
            distance_to_goal=jnp.where(started, start_distance, state.distance_to_goal),
            flown_distance=jnp.where(started, 0.0, state.flown_distance),
            min_clearance=jnp.where(started, jnp.inf, state.min_clearance),
            yaw_error_times_speed=jnp.where(started, 0.0, state.yaw_error_times_speed),
            horizontal_speed_sum=jnp.where(started, 0.0, state.horizontal_speed_sum),
            angular_velocity_squared_sum=jnp.where(
                started, 0.0, state.angular_velocity_squared_sum
            ),
            action_change_squared_sum=jnp.where(started, 0.0, state.action_change_squared_sum),
        )
