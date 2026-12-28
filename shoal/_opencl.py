"""Defer OpenCL discovery and bindings on the CUDA command path."""


def __getattr__(name):
    """Forward the original objects, including OpenCL exceptions and vector types."""
    import pyopencl
    return getattr(pyopencl, name)
