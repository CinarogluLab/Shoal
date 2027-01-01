"""Executable entry point that preserves imports from the shoal package."""

from multiprocessing import freeze_support
from pathlib import Path
import sys


if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        runtime = Path(sys.executable).resolve().parent / "cuda-runtime"
        if runtime.is_dir():
            from shoal._cuda_setup import activate

            activate(runtime)
        if sys.argv[1:] == ["install-cuda"]:
            from zipfile import BadZipFile

            from shoal._cuda_setup import install

            try:
                install(runtime)
            except (OSError, RuntimeError, ImportError, BadZipFile) as exc:
                raise SystemExit(f"CUDA setup failed: {exc}") from exc
            raise SystemExit(0)
    freeze_support()
    from shoal.__main__ import main

    raise SystemExit(main())
