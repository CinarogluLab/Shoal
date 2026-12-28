"""GPU docking with Vina-style scoring."""

__version__ = "0.1.4"

# The CLI, optional tuner and CUDA scheduler share this limit.
_MAX_STREAMS = 20
