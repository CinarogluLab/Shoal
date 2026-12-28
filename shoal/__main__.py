"""CLI entry point. Overlap optional CUDA initialization with Python imports."""

import os
import sys

from . import _MAX_STREAMS


def _prime_cuda(held):
    """Retain the sole visible primary context until the command has opened its session."""
    import ctypes as ct

    try:
        if os.name == "nt":
            # LOAD_LIBRARY_SEARCH_SYSTEM32 avoids searching the working directory.
            driver = ct.WinDLL("nvcuda.dll", winmode=0x800)
        else:
            driver = ct.CDLL("libcuda.so.1")
        count = ct.c_int()
        if driver.cuInit(0) or driver.cuDeviceGetCount(ct.byref(count)) or count.value != 1:
            return
        device, context = ct.c_int(), ct.c_void_p()
        if driver.cuDeviceGet(ct.byref(device), 0):
            return
        release = driver.cuDevicePrimaryCtxRelease_v2
        if not driver.cuDevicePrimaryCtxRetain(ct.byref(context), device):
            held.append((release, device))
    except (OSError, AttributeError):
        # Device discovery in the ordinary CLI is responsible for diagnostics.
        return


def _load_driver():
    """Overlap driver imports with CLI initialization. Normal validation reports errors."""
    try:
        from . import _cuda_backend  # noqa: F401
    except (ImportError, OSError):
        pass


def main(argv=None):
    """Invoke the parser; startup work is optional and never selects a different device."""
    args = sys.argv[1:] if argv is None else list(argv)
    startup = None
    held = []
    if (sys.platform in ("win32", "linux") and "--backend" in args and "cuda" in args
            and "--streams" in args and args.index("--streams") + 1 < len(args)
            and args[args.index("--streams") + 1] in {str(i) for i in range(1, _MAX_STREAMS + 1)}
            and not {"--help", "-h", "--version", "--list-devices"}.intersection(args)):
        import threading

        startup = threading.Thread(target=_prime_cuda, args=(held,))
        startup.start()
        loader = threading.Thread(target=_load_driver)
        loader.start()
        from . import _prefetch
        _prefetch.start(args)
    try:
        from .cli import main as command

        return command(args)
    finally:
        if startup is not None:
            loader.join()
            _prefetch.close()
            startup.join()
        for release, device in held:
            release(device)


if __name__ == "__main__":
    raise SystemExit(main())
else:
    # Retain these imports for callers of the original command-line helpers.
    from .cli import _drain, read_box, read_index
