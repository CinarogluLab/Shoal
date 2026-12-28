"""GPU docking with Vina-style scoring."""

__version__ = "0.1.5"

# The CLI, optional tuner and CUDA scheduler share this limit.
_MAX_STREAMS = 20
