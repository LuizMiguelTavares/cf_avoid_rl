from gymnasium.envs.registration import register

from crazyflie_rl_obstacles.envs.obstacle_avoidance_env import ObstacleAvoidanceEnv

__all__ = ["ObstacleAvoidanceEnv"]

register(id="CrazyflieObstacleAvoidance-v0", vector_entry_point=ObstacleAvoidanceEnv)
