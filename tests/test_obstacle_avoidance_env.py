import jax.numpy as jnp
import numpy as np

from crazyflie_rl_obstacles.envs import ObstacleAvoidanceEnv


def test_reset_and_step_shapes():
    env = ObstacleAvoidanceEnv(num_envs=8, n_obstacles=3)
    obs, _ = env.reset(seed=0)
    assert obs["difference_to_goal"].shape == (8, 3)
    assert obs["obstacles_rel"].shape == (8, 6)
    action = np.stack([env.single_action_space.sample() for _ in range(8)])
    obs, reward, terminated, truncated, _ = env.step(action)
    assert reward.shape == (8,)
    assert terminated.shape == (8,) and truncated.shape == (8,)
    env.close()


def test_collision_terminates():
    env = ObstacleAvoidanceEnv(num_envs=2, n_obstacles=1)
    env.reset(seed=0)
    # Coloca o obstáculo do mundo 0 exatamente sobre o drone
    pos = env.sim.data.states.pos[:, 0, :2]
    env._obstacles = env._obstacles.at[0, 0].set(pos[0])
    env._obstacles = env._obstacles.at[1, 0].set(pos[1] + 1.0)
    assert bool(env.collided()[0]) and not bool(env.collided()[1])
    assert bool(env.terminated()[0])
    assert jnp.isclose(env.reward()[0], -10.0)
    env.close()
