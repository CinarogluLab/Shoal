"""Cache the sorted membership of a flat ligand directory, never its contents."""

from hashlib import sha256
from itertools import pairwise
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def _index_path(directory):
    """Keep one replaceable file per library outside the user's input tree."""
    root = os.environ.get("SHOAL_INDEX_CACHE")
    folder = Path(root) if root else Path.home() / ".cache" / "shoal" / "ligands"
    key = sha256(os.fsencode(directory.resolve())).hexdigest()
    return folder / f"{key}.json"


def _publish(path, names):
    """Publish a complete snapshot even when multiple jobs index the same library."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    pending = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    temporary = Path(pending.name)
    try:
        with pending:
            json.dump(names, pending, separators=(",", ":"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _ordered_names(directory, names):
    """Reuse the cached order only if it lists each current file exactly once."""
    try:
        path = _index_path(directory)
    except (OSError, RuntimeError):
        path = None  # A home directory is optional on headless workers.
    # Match sorted(Path.glob(...)) on each platform, including Windows case folding.
    key = str.lower if os.name == "nt" else None
    if path is not None:
        try:
            cached = json.loads(path.read_bytes())
            if (isinstance(cached, list) and len(cached) == len(names)
                    and set(cached) == set(names)):
                ordered = map(key, cached) if key else cached
                if all(a <= b for a, b in pairwise(ordered)):
                    return cached
        except (OSError, ValueError, TypeError, RecursionError):
            pass  # Absent, malformed and unreadable indexes are all cache misses.

    names.sort(key=key)
    if path is not None:
        try:
            _publish(path, names)
        except OSError:
            pass  # Read-only cache or a concurrent writer. The live list is valid.
    return names


def directory_ligands(directory):
    """List top-level PDBQT files for docking and tuning in deterministic order."""
    if not directory.is_dir():
        raise ValueError(f"Ligand directory does not exist or is not a directory: {directory}")
    # The directory timestamp alone can miss changes on some filesystems. Check
    # all names in one pass, using file types supplied by the directory listing.
    with os.scandir(directory) as entries:
        names = [entry.name for entry in entries
                 if os.path.normcase(entry.name).endswith(".pdbqt") and entry.is_file()]
    if not names:
        raise ValueError(f"No PDBQT ligands in {directory}")
    return [directory / name for name in _ordered_names(directory, names)]
