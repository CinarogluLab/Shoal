"""GPU docking with Vina-style scoring."""

__version__ = "1.2.0"

# The CLI, optional tuner and CUDA scheduler share this limit.
_MAX_STREAMS = 20
