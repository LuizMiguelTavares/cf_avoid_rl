"""Shared test setup."""

import os

# Without this, JAX reserves 75% of the GPU memory when it starts. Next to the desktop and the
# editor, that does not fit on the lab laptop's 8 GB card, and GPU libraries fail to start.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
