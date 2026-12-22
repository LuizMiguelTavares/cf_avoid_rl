"""Geometry helpers shared by the sensors and the task.

Products are written component by component (x, y, z) instead of with matrix products: on recent
NVIDIA GPUs, JAX computes float32 matrix products with reduced precision by default, and
element-wise code also lets XLA fuse long computations into one GPU kernel.
"""

from jax import Array


def matrix_times_vector(matrix: Array, vectors: Array) -> tuple[Array, Array, Array]:
    """Return the x, y, z components of matrix @ v for every v in `vectors` (shape (..., 3))."""
    x, y, z = vectors[..., 0], vectors[..., 1], vectors[..., 2]
    return (
        matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2] * z,
        matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2] * z,
        matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2] * z,
    )
