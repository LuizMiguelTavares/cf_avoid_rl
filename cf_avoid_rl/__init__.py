"""Obstacle avoidance for the Crazyflie with reinforcement learning."""

import os

# Crazyflow needs SciPy's array API, which must be switched on before SciPy is first imported.
os.environ.setdefault("SCIPY_ARRAY_API", "1")
