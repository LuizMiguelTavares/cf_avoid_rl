"""The Crazyflie in Crazyflow, for many environments at once.

The policy runs at 100 Hz and commands body rates and a collective thrust. Between its decisions,
Crazyflow's body-rate controller and the drone dynamics run at 500 Hz. Crazyflow simulates all
environments as one batch (its data has one row per environment), so these functions work on all of
them at once; the task functions, written for one environment, are vmapped over them.

Adapted from the functional environment of crazyflow_experiments (MIT license, LearnSysLab).
"""

import jax.numpy as jnp
import numpy as np
from crazyflow import Control, Drone, Dynamics, Sim
from crazyflow.control.transform import motor_force2rotor_vel
from crazyflow.sim.data import SimData
from crazyflow.utils import leaf_replace
from jax import Array
from jax.scipy.spatial.transform import Rotation

from cf_avoid_rl.config import DroneConfig


def without_attitude_terms(data: SimData) -> SimData:
    """Pure body-rate tracking: zero the gains (kR, ki_m) of the attitude terms that level the drone.

    Crazyflow's body-rate mode copies the Mellinger controller, whose attitude terms pull the drone
    back to level and stop a steady roll command after a few degrees.
    """
    body_rate = data.controls.body_rate
    params = dict(
        body_rate.params,
        kR=jnp.zeros_like(body_rate.params["kR"]),
        ki_m=jnp.zeros_like(body_rate.params["ki_m"]),
    )
    return data.replace(controls=data.controls.replace(body_rate=body_rate.replace(params=params)))


class DroneEnv:
    """Crazyflie dynamics with body-rate control, for `num_envs` environments.

    The simulation data (Crazyflow's `SimData`) goes in and out of every function, so a whole
    rollout can be compiled into one `jax.lax.scan`.
    """

    def __init__(
        self,
        drone: DroneConfig,
        num_envs: int,
        policy_frequency: int = 100,
        simulation_frequency: int = 500,
        device: str = "cpu",
    ):
        if simulation_frequency % policy_frequency != 0:
            raise ValueError("The simulation frequency must be a multiple of the policy frequency")
        self.sim = Sim(
            n_worlds=num_envs,
            drone=Drone(drone.crazyflow_model),
            dynamics=Dynamics.first_principles,  # the only dynamics with body-rate control
            control=Control.body_rate,
            freq=simulation_frequency,
            body_rate_freq=simulation_frequency,
            device=device,
        )
        if not drone.attitude_leveling:
            self.sim.data = without_attitude_terms(self.sim.data)
            self.sim.build_default_data()  # resets start from this data
        self.num_envs = num_envs
        self.substeps = simulation_frequency // policy_frequency
        self.dt = 1.0 / policy_frequency

        params = self.sim.data.params
        self.mass = float(params.mass[0])
        self.gravity = float(-params.gravity_vec[2])
        self.max_body_rates = jnp.array(
            [drone.max_roll_pitch_rate, drone.max_roll_pitch_rate, drone.max_yaw_rate]
        )
        self.min_acceleration = drone.min_collective_acceleration
        self.max_acceleration = drone.max_collective_acceleration
        hover_force_per_motor = np.array([self.mass * self.gravity / 4])
        self.hover_rotor_velocity = float(
            motor_force2rotor_vel(hover_force_per_motor, np.asarray(params.rpm2thrust))[0]
        )

    def initial_data(self) -> SimData:
        """Simulation data of all environments, before any reset."""
        return self.sim.data

    def scale_action(self, action: Array) -> Array:
        """From network outputs in [-1, 1] to Crazyflow commands [wx, wy, wz, thrust in N].

        Body rates scale linearly to their limits. The collective acceleration is linear on each
        side of zero: -1 gives the minimum, 0 hovers and +1 gives the maximum.
        """
        action = jnp.clip(action, -1.0, 1.0)
        body_rates = action[..., :3] * self.max_body_rates
        thrust_action = action[..., 3]
        acceleration = jnp.where(
            thrust_action < 0.0,
            self.gravity + thrust_action * (self.gravity - self.min_acceleration),
            self.gravity + thrust_action * (self.max_acceleration - self.gravity),
        )
        return jnp.concatenate([body_rates, (self.mass * acceleration)[..., None]], axis=-1)

    def action_from_commands(self, body_rates: Array, acceleration: Array) -> Array:
        """The action in [-1, 1] for these body rates (rad/s) and collective acceleration (m/s²).

        The inverse of `scale_action`; commands beyond the limits are clipped.
        """
        rates = body_rates / self.max_body_rates
        thrust = jnp.where(
            acceleration < self.gravity,
            (acceleration - self.gravity) / (self.gravity - self.min_acceleration),
            (acceleration - self.gravity) / (self.max_acceleration - self.gravity),
        )
        return jnp.clip(jnp.concatenate([rates, thrust[..., None]], axis=-1), -1.0, 1.0)

    def reset(
        self,
        data: SimData,
        mask: Array,
        position: Array,
        rotation: Array,
        velocity: Array,
        angular_velocity: Array,
    ) -> SimData:
        """Put the environments selected by `mask` in the given state, with the motors at hover.

        Arrays have one row per environment; rows outside the mask are ignored. Rotations take the
        body frame to the world frame, velocities are in the world frame and angular velocities in
        the body frame.
        """
        data = self.sim._reset(data, self.sim.default_data, mask)
        quaternion = Rotation.from_matrix(rotation).as_quat()  # x, y, z, w, like Crazyflow
        rotor_velocity = jnp.full((self.num_envs, 1, 4), self.hover_rotor_velocity)
        states = leaf_replace(
            data.states,
            mask,
            pos=position[:, None],
            quat=quaternion[:, None],
            vel=velocity[:, None],
            ang_vel=angular_velocity[:, None],
            rotor_vel=rotor_velocity,
        )
        return data.replace(states=states)

    def step(self, data: SimData, action: Array) -> SimData:
        """Apply the action of every environment and simulate one policy period."""
        commands = self.scale_action(action)[:, None, :]
        body_rate = data.controls.body_rate.replace(staged_cmd=commands)
        data = data.replace(controls=data.controls.replace(body_rate=body_rate))
        return self.sim._step(data, self.substeps)

    @staticmethod
    def drone_state(data: SimData) -> tuple[Array, Array, Array, Array]:
        """Position, rotation (body to world), velocity (world) and angular velocity (body)."""
        states = data.states
        rotation = Rotation.from_quat(states.quat[:, 0]).as_matrix()
        return states.pos[:, 0], rotation, states.vel[:, 0], states.ang_vel[:, 0]
