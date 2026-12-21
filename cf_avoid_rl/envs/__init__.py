from gymnasium.envs.registration import register

from cf_avoid_rl.envs.obstacle_avoidance_env import ObstacleAvoidanceEnv

__all__ = ["ObstacleAvoidanceEnv"]

register(id="CrazyflieObstacleAvoidance-v0", vector_entry_point=ObstacleAvoidanceEnv)
