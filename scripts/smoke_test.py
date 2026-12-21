"""Roda o ambiente com ações aleatórias para checar que tudo funciona e medir a velocidade.

Run with
    uv run python scripts/smoke_test.py --num-envs 1024 --steps 500
"""

import argparse
import time

import jax
import numpy as np

from crazyflie_rl_obstacles.envs import ObstacleAvoidanceEnv


def main(num_envs: int, steps: int, device: str):
    env = ObstacleAvoidanceEnv(num_envs=num_envs, device=device)
    env.reset(seed=0)
    low, high = env.single_action_space.low, env.single_action_space.high
    rng = np.random.default_rng(0)

    n_done = n_collisions = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        action = rng.uniform(low, high, size=(num_envs, low.shape[0])).astype(np.float32)
        n_collisions += int(env.collided().sum())
        _, reward, terminated, truncated, _ = env.step(action)
        n_done += int((terminated | truncated).sum())
    jax.block_until_ready(reward)
    dt = time.perf_counter() - t0

    print(f"device={env.device}  envs={num_envs}  steps={steps}")
    print(f"episodes finished: {n_done}, collisions: {n_collisions}")
    print(f"throughput: {num_envs * steps / dt:,.0f} env steps/s")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    main(**vars(parser.parse_args()))
