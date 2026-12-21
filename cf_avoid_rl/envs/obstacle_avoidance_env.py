"""Ambiente de desvio de obstáculos para o Crazyflie, construído sobre o DroneEnv do Crazyflow.

O drone começa de um lado da arena e precisa chegar ao objetivo do outro lado, passando por
obstáculos cilíndricos verticais (altura infinita) sorteados entre os dois. Os obstáculos são
analíticos: a colisão é testada pela distância horizontal ao eixo de cada cilindro, sem geometria
na cena MuJoCo. Isso mantém tudo em JAX e permite milhares de ambientes em paralelo.

Primeira versão: o agente recebe a posição relativa dos obstáculos diretamente na observação.
Sensores (raios tipo lidar ou profundidade via `crazyflow.sim.sensors.depth`) vêm depois.
"""

from functools import partial

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from crazyflow.drones import Drone
from crazyflow.dynamics import Dynamics
from crazyflow.envs.drone_env import DroneEnv
from crazyflow.sim.data import SimData
from crazyflow.utils import leaf_replace
from gymnasium import spaces
from gymnasium.vector.utils import batch_space
from jax import Array


class ObstacleAvoidanceEnv(DroneEnv):
    """Reach a goal position while avoiding vertical cylindrical obstacles."""

    def __init__(
        self,
        n_obstacles: int = 4,
        obstacle_radius: float = 0.15,
        drone_radius: float = 0.08,
        safety_margin: float = 0.2,
        arena_half_size: float = 2.5,
        max_height: float = 2.5,
        start_pos_min: Array | None = None,
        start_pos_max: Array | None = None,
        goal_pos_min: Array | None = None,
        goal_pos_max: Array | None = None,
        obstacle_xy_min: Array | None = None,
        obstacle_xy_max: Array | None = None,
        num_envs: int = 1,
        max_episode_time: float = 10.0,
        dynamics: Dynamics = Dynamics.so_rpy,
        drone: Drone = Drone.cf21B_500,
        freq: int = 50,
        device: str = "cpu",
    ):
        # Regiões de sorteio (m): início em x < 0, objetivo em x > 0, obstáculos no meio
        self.start_pos_min = (
            jnp.array([-1.8, -0.5, 0.8]) if start_pos_min is None else start_pos_min
        )
        self.start_pos_max = jnp.array([-1.5, 0.5, 1.2]) if start_pos_max is None else start_pos_max
        self.goal_pos_min = jnp.array([1.5, -0.5, 0.8]) if goal_pos_min is None else goal_pos_min
        self.goal_pos_max = jnp.array([1.8, 0.5, 1.2]) if goal_pos_max is None else goal_pos_max
        self.obstacle_xy_min = (
            jnp.array([-0.9, -0.7]) if obstacle_xy_min is None else obstacle_xy_min
        )
        self.obstacle_xy_max = jnp.array([0.9, 0.7]) if obstacle_xy_max is None else obstacle_xy_max

        self.n_obstacles = n_obstacles
        self.obstacle_radius = obstacle_radius
        self.drone_radius = drone_radius
        self.safety_margin = safety_margin
        self.arena_half_size = arena_half_size
        self.max_height = max_height

        reset_randomization = partial(
            self._reset_randomization, pmin=self.start_pos_min, pmax=self.start_pos_max
        )
        super().__init__(
            num_envs=num_envs,
            max_episode_time=max_episode_time,
            dynamics=dynamics,
            drone=drone,
            freq=freq,
            device=device,
            reset_randomization=reset_randomization,
        )
        self.jax_key = jax.device_put(
            jax.random.key(int(self.np_random.random() * 2**32)), self.device
        )

        spec = dict(self.single_observation_space.items())
        spec["difference_to_goal"] = spaces.Box(-np.inf, np.inf, shape=(3,))
        # Posição xy relativa de cada obstáculo, ordenada do mais próximo ao mais distante
        spec["obstacles_rel"] = spaces.Box(-np.inf, np.inf, shape=(2 * n_obstacles,))
        self.single_observation_space = spaces.Dict(spec)
        self.observation_space = batch_space(self.single_observation_space, self.sim.n_worlds)

        n = self.sim.n_worlds
        self._goal = jnp.zeros((n, 3), dtype=jnp.float32, device=self.device)
        self._obstacles = jnp.zeros((n, n_obstacles, 2), dtype=jnp.float32, device=self.device)

    # ------------------------------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------------------------------
    def _reset(self, mask: Array | None = None, options: dict | None = None):
        self.jax_key, goal_key, obs_key = jax.random.split(self.jax_key, 3)
        self._goal = self._sample_uniform(
            goal_key, self._goal, self.goal_pos_min, self.goal_pos_max, mask
        )
        self._obstacles = self._sample_uniform(
            obs_key, self._obstacles, self.obstacle_xy_min, self.obstacle_xy_max, mask
        )
        self.sim.reset(mask=mask)

    @staticmethod
    @jax.jit
    def _sample_uniform(
        key: Array, current: Array, vmin: Array, vmax: Array, mask: Array | None
    ) -> Array:
        new = jax.random.uniform(key, shape=current.shape, minval=vmin, maxval=vmax)
        if mask is not None:
            mask = mask.reshape(mask.shape + (1,) * (current.ndim - 1))
            new = jnp.where(mask, new, current)
        return new

    @staticmethod
    def _reset_randomization(
        data: SimData, _: SimData, mask: Array, pmin: Array, pmax: Array
    ) -> SimData:
        # Começa parado em uma posição sorteada na região de início
        shape = (data.core.n_worlds, data.core.n_drones, 3)
        key, pos_key = jax.random.split(data.core.rng_key)
        data = data.replace(core=data.core.replace(rng_key=key))
        pos = jax.random.uniform(key=pos_key, shape=shape, minval=pmin, maxval=pmax)
        vel = jnp.zeros(shape)
        return data.replace(states=leaf_replace(data.states, mask, pos=pos, vel=vel))

    # ------------------------------------------------------------------------------------------
    # Observação, recompensa e término
    # ------------------------------------------------------------------------------------------
    def obs(self) -> dict[str, Array]:
        obs = super().obs()
        pos = self.sim.data.states.pos[:, 0, :]
        obs["difference_to_goal"] = self._goal - pos
        obs["obstacles_rel"] = self._obstacles_rel(pos, self._obstacles)
        return obs

    @staticmethod
    @jax.jit
    def _obstacles_rel(pos: Array, obstacles: Array) -> Array:
        rel = obstacles - pos[:, None, :2]  # (n_worlds, n_obstacles, 2)
        order = jnp.argsort(jnp.linalg.norm(rel, axis=-1), axis=-1)
        rel = jnp.take_along_axis(rel, order[..., None], axis=1)
        return rel.reshape(rel.shape[0], -1)

    def clearance(self) -> Array:
        """Smallest distance between the drone hull and any obstacle surface (m)."""
        return self._clearance(
            self.sim.data.states.pos, self._obstacles, self.obstacle_radius + self.drone_radius
        )

    @staticmethod
    @jax.jit
    def _clearance(pos: Array, obstacles: Array, radius: float) -> Array:
        dist = jnp.linalg.norm(obstacles - pos[:, 0, None, :2], axis=-1)
        return jnp.min(dist, axis=-1) - radius

    def collided(self) -> Array:
        return self.clearance() < 0.0

    def terminated(self) -> Array:
        return self._terminated_full(
            self.sim.data.states.pos, self.clearance(), self.arena_half_size, self.max_height
        )

    @staticmethod
    @jax.jit
    def _terminated_full(
        pos: Array, clearance: Array, arena_half_size: float, max_height: float
    ) -> Array:
        p = pos[:, 0, :]
        crashed = p[:, 2] < 0.0
        out_of_arena = jnp.any(jnp.abs(p[:, :2]) > arena_half_size, axis=-1) | (
            p[:, 2] > max_height
        )
        return crashed | out_of_arena | (clearance < 0.0)

    def reward(self) -> Array:
        return self._reward(
            self.terminated(),
            self.sim.data.states.pos,
            self._goal,
            self.clearance(),
            self.safety_margin,
        )

    @staticmethod
    @jax.jit
    def _reward(
        terminated: Array, pos: Array, goal: Array, clearance: Array, safety_margin: float
    ) -> Array:
        # Rascunho inicial: atração ao objetivo + penalidade suave perto dos obstáculos
        dist_goal = jnp.linalg.norm(pos[:, 0, :] - goal, axis=-1)
        reward = jnp.exp(-1.0 * dist_goal)
        reward -= 2.0 * jnp.clip(safety_margin - clearance, 0.0, None)
        return jnp.where(terminated, -10.0, reward)

    # ------------------------------------------------------------------------------------------
    # Visualização
    # ------------------------------------------------------------------------------------------
    def render(self):
        viewer = self.sim.viewer
        if viewer is not None:
            viewer.viewer.add_marker(
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=np.array([0.05, 0.05, 0.05]),
                pos=np.array(self._goal[0]),
                rgba=np.array([0, 1, 0, 0.6]),
            )
            half_height = self.max_height / 2
            for xy in np.array(self._obstacles[0]):
                viewer.viewer.add_marker(
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    size=np.array([self.obstacle_radius, self.obstacle_radius, half_height]),
                    pos=np.array([xy[0], xy[1], half_height]),
                    rgba=np.array([1, 0, 0, 0.5]),
                )
        self.sim.render()
