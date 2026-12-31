"""Start one read window during CLI import. On a stale or unsupported hint use the normal reader."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

pool = None
hint = None


def _read(directory, n):
    """Load one bounded window using the normal index and parser."""
    from .ligand_index import directory_ligands

    if not directory.is_dir():
        return None
    items = directory_ligands(directory)[:n]
    paths = [str(path) for path in items]
    stamps = [_stamp(path) for path in paths]
    from ._cuda_host import host_window

    data = host_window([(path, None) for path in paths])
    return paths, stamps, data


def _stamp(name):
    """Detect replacement or modification before consuming prefetched input."""
    s = os.stat(name)
    return s.st_ino, s.st_mtime_ns, s.st_size, s.st_ctime_ns


def start(args):
    """Speculate only for a single ligand directory in a command-line invocation."""
    global pool, hint
    if any(arg.split("=", 1)[0] == "--local-scratch" for arg in args):
        return  # Never open shared files speculatively during local staging.
    if not (
        args.count("--ligand-dir") == 1 and "--ligand" not in args and "--ligand-index" not in args
    ):
        return
    index = args.index("--ligand-dir") + 1
    if index == len(args) or args[index].startswith("-"):
        return
    size = 512
    pool = ThreadPoolExecutor(max_workers=1)
    hint = pool.submit(_read, Path(args[index]), size)


def consume(paths, plain):
    """Honor the final planner's input order and verify the prefetched entries are current."""
    if hint is not None:
        try:
            result = hint.result()
            if result:
                names, stamps, data = result
                if names == [str(p) for p in paths] and stamps == [_stamp(p) for p in names]:
                    return data
        except (OSError, RuntimeError, ValueError, ImportError):
            pass
    return plain([(p, None) for p in paths])


def close():
    """Wait for the outstanding read and release any unconsumed data."""
    global pool, hint
    if pool is not None:
        pool.shutdown()
    hint = pool = None
