"""Curriculum on the number of obstacles: a seed moves to the next level once it masters the current.

After every training iteration, a moving average of the success rate (episodes that ended in that
iteration) is updated. When it reaches the threshold, after a minimum number of iterations at the
level, the seed moves up one level and the average starts again. Levels never go down.
"""

from dataclasses import dataclass

import jax.numpy as jnp
from flax import struct
from jax import Array


@struct.dataclass
class CurriculumProgress:
    """How a seed is doing at its current level."""

    success_average: Array  # moving average of the training success rate at this level
    iterations_at_level: Array


def new_progress() -> CurriculumProgress:
    return CurriculumProgress(success_average=jnp.array(0.0), iterations_at_level=jnp.array(0))


def advance(
    progress: CurriculumProgress,
    level: Array,
    success_rate: Array,
    threshold: float,
    smoothing: float,
    min_iterations: int,
    max_level: int,
) -> tuple[CurriculumProgress, Array]:
    """Update the progress with one iteration's success rate; return it and the (new) level.

    `smoothing` is the weight of the newest iteration in the average. An iteration where no episode
    ended (NaN rate) leaves the average as it was.
    """
    average = jnp.where(
        jnp.isfinite(success_rate),
        (1.0 - smoothing) * progress.success_average + smoothing * success_rate,
        progress.success_average,
    )
    iterations = progress.iterations_at_level + 1
    move_up = (average >= threshold) & (iterations >= min_iterations) & (level < max_level)
    progress = CurriculumProgress(
        success_average=jnp.where(move_up, 0.0, average),
        iterations_at_level=jnp.where(move_up, 0, iterations),
    )
    return progress, level + move_up.astype(level.dtype)


@dataclass(frozen=True)
class CurriculumSettings:
    threshold: float  # success rate that moves a seed to the next level
    smoothing: float  # weight of the newest iteration in the moving average
    min_iterations: int  # iterations a seed stays at least at every level
