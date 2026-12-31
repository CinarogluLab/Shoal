"""Optional native I/O and topology for the rigid Vina CUDA stream path.

The caller selects the fast path. Only an explicit host call probes the library,
which is built from this checkout with scripts/build_cuda_host.py. The Python
parser and writer remain authoritative for unsupported inputs and outputs.
"""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import platform
import sys

import numpy as np

from .structure import (
    _CANONICAL, _CARBONS, _COVALENT, _FIXED_TYPES, _HYDROGENS, _OTHER_METALS,
    Ligand, read_ligand,
)


_WINDOWS = sys.platform == "win32"
_PATH = ct.c_wchar_p if _WINDOWS else ct.c_char_p
_DLL = (Path(__file__).resolve().parents[1] / "native" / "build" /
        ("shoal_cuda_host.dll" if _WINDOWS else "shoal_cuda_host.so"))
_WINDOW = 1024
_STRIDE = 8192
_MAX_BYTES = 65536
# See native/host.h. The first n*t bytes of affected are dense, as are axes
# and peers. Each returned array keeps its NumPy buffer alive independently.
_RECORD = np.dtype([
    ("length", np.int32), ("rot2", np.int32),
    ("n", np.int32), ("t", np.int32), ("root", np.int32),
    ("xyz", np.float32, (64, 3)), ("lines", np.int32, 64), ("axes", np.int32, (32, 2)),
    ("affected", np.bool_, 32 * 64), ("types", np.int32, 64),
    ("mask", np.uint32, 64), ("offsets", np.int32, 65), ("peers", np.int32, 64 * 64),
], align=True)


def supported_platform():
    """Match the host build targets even when validating a direct pipeline call."""
    if sys.platform == "win32":
        # Test the interpreter ABI, avoiding a WMI query on Windows startup.
        import sysconfig
        return ct.sizeof(ct.c_void_p) == 8 and sysconfig.get_platform() == "win-amd64"
    return (sys.platform == "linux" and ct.sizeof(ct.c_void_p) == 8
            and platform.machine().lower() in ("amd64", "x86_64"))


@lru_cache(maxsize=1)
def _library():
    """Load only the local versioned ABI, never a library found via PATH or cwd."""
    if not supported_platform() or not _DLL.is_file():
        return None
    try:
        lib = ct.CDLL(str(_DLL))
        lib.shoal_host_v1.argtypes = []
        lib.shoal_host_v1.restype = ct.c_size_t
        if lib.shoal_host_v1() != _RECORD.itemsize:
            return None
        ptr = ct.c_void_p
        lib.read_window.argtypes = [
            ct.c_int, ct.POINTER(_PATH), ptr, ct.c_int, ptr, ct.c_size_t, ptr, ptr, ptr,
        ]
        lib.read_window.restype = ct.c_int
        if hasattr(lib, "parse_window"):
            lib.parse_window.argtypes = [
                ct.c_int, ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_int),
                ptr, ct.c_size_t, ptr, ptr, ptr,
            ]
            lib.parse_window.restype = ct.c_int
        lib.emit_top.argtypes = [_PATH, ct.c_char_p, ct.c_int, ct.c_char_p, ptr, ct.c_int]
        lib.emit_top.restype = ct.c_int
        lib.emit_many.argtypes = [
            ct.c_int, ct.POINTER(_PATH), ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_char_p), ct.POINTER(ptr), ct.POINTER(ct.c_int), ct.POINTER(ct.c_int),
        ]
        lib.emit_many.restype = None
    except (AttributeError, OSError):
        return None
    return lib


def host_available():
    """Check whether the optional host library is usable in this process."""
    return _library() is not None


def _tag(kind):
    """Encode XS base type and neighbor flags used by native/geometry.cpp."""
    polar = {"N": 2, "NA": 4, "O": 6, "OA": 8}
    base = polar.get(kind, _FIXED_TYPES.get(kind, 16))
    hetero = kind not in _CARBONS | _HYDROGENS | _OTHER_METALS
    return ((base + 1) | (256 if kind in _CARBONS else 0) | (512 if kind in polar else 0)
            | (1024 if kind == "HD" else 0) | (2048 if kind in _HYDROGENS else 0)
            | (4096 if hetero else 0))


def _tables():
    """Derive the native lookup tables from Shoal's canonical type definitions."""
    codes = {kind: i for i, kind in enumerate(sorted(set(_CANONICAL.values())))}
    symbols = np.full(128 * 128, 255, dtype=np.uint8)
    radii = np.zeros(256, dtype=np.float64)
    tags = np.zeros(256, dtype=np.int32)
    for name, kind in _CANONICAL.items():
        if name.isascii() and 1 <= len(name) <= 2 and codes[kind] < 255:
            key = ord(name[0]) + (128 * ord(name[1]) if len(name) == 2 else 0)
            symbols[key] = codes[kind]
            radii[codes[kind]] = _COVALENT.get(kind, 1.75)
            tags[codes[kind]] = _tag(kind)
    return symbols, radii, tags


_SYMBOLS, _RADII, _TAGS = _tables()


class _WindowLigand(Ligand):
    """Keep numeric arrays and PDBQT bytes ready. Decode only for Python consumers."""

    def __getattr__(self, key):
        """Materialize compatibility fields once, preserving source and peer order."""
        if key == "lines":
            data = self._raw.decode("ascii").splitlines()
        elif key == "atom_lines":
            data = self._atom_rows.tolist()
        elif key == "peers":
            _, offsets, ids = self._fast_peers
            cuts, flat = offsets.tolist(), ids.tolist()
            data = [flat[i:j] for i, j in zip(cuts, cuts[1:])]
        else:
            raise AttributeError(key)
        setattr(self, key, data)
        return data


def _path(path):
    """Preserve wide Windows names and Linux filesystem bytes, including surrogate escapes."""
    value = os.fspath(path)
    if _WINDOWS:
        return value if isinstance(value, str) and "\0" not in value else None
    try:
        encoded = os.fsencode(value)
    except UnicodeEncodeError:
        return None
    return encoded if b"\0" not in encoded else None


def _load(lib, chunk, stride):
    """Read a bounded group and compute each pivot with its original root length."""
    count = len(chunk)
    paths = (_PATH * count)(*(_path(item[0]) for item in chunk))
    text = np.empty((count, stride), dtype=np.uint8)
    records = np.empty(count, dtype=_RECORD)
    if not lib.read_window(count, paths, text.ctypes.data, stride, records.ctypes.data,
                           records.itemsize, _SYMBOLS.ctypes.data, _RADII.ctypes.data,
                           _TAGS.ctypes.data):
        return [None] * count

    return _materialize(records, text)


def parse_buffers(buffers):
    """Parse staged bytes with exactly the file reader's native size cutoffs."""
    lib = _library()
    count = len(buffers)
    if not count or count > _WINDOW or not hasattr(lib, "parse_window"):
        return [None] * count
    lengths = (ct.c_int * count)(*(len(b) if len(b) < _STRIDE else 0 for b in buffers))
    records = np.empty(count, dtype=_RECORD)
    if not lib.parse_window(count, (ct.c_char_p * count)(*buffers), lengths, records.ctypes.data,
                            records.itemsize, _SYMBOLS.ctypes.data, _RADII.ctypes.data,
                            _TAGS.ctypes.data):
        return [None] * count
    return _materialize(records, buffers)


def _materialize(records, text):
    """Build ligands with the same pivots from native file or in-memory records."""
    count = len(records)
    # Use NumPy's original float32 reduction order, including for mixed roots.
    roots = np.where(records["length"] != 0, records["root"], 0)
    xyz = records["xyz"]
    pivots = np.empty((count, 3), dtype=np.float32)
    for size in np.unique(roots):
        if size:
            ids = np.flatnonzero(roots == size)
            pivots[ids] = xyz[ids, :size, :].mean(axis=1)

    results = []
    for j, row in enumerate(records):
        length = int(row["length"])
        if not length:
            results.append(None)
            continue
        n, t = int(row["n"]), int(row["t"])
        obj = object.__new__(_WindowLigand)
        obj.coords = xyz[j, :n]
        obj.pivot = pivots[j]
        obj.types = row["types"][:n]
        obj.axes = row["axes"][:t]
        obj.affected = row["affected"][:n*t].reshape(t, n)
        obj._atom_rows = row["lines"][:n]
        obj.rotors = 0.5 * int(row["rot2"])
        obj.normalization = 1.0 + 0.05846 * obj.rotors
        offsets = row["offsets"][:n + 1]
        obj._fast_peers = row["mask"][:n], offsets, row["peers"][:int(offsets[-1])]
        obj._raw = text[j, :length].tobytes() if isinstance(text, np.ndarray) else text[j]
        results.append(obj)
    return results


def host_window(chunk, metrics=None):
    """Return one ligand or None per (input, destination), without dropping failures."""
    lib = _library()
    if lib is None:
        return [None] * len(chunk)
    results = []
    for start in range(0, len(chunk), _WINDOW):
        results.extend(_load(lib, chunk[start:start + _WINDOW], _STRIDE))
    if metrics is not None:
        metrics["host_loads"] = metrics.get("host_loads", 0) + sum(x is not None for x in results)
    return results


def read_compact(path, metrics=None):
    """Use the same native parser for individual files up to 65535 bytes."""
    lib = _library()
    if lib is not None:
        ligand = _load(lib, [(path, None)], _MAX_BYTES)[0]
        if ligand is not None:
            if metrics is not None:
                metrics["native_reads"] = metrics.get("native_reads", 0) + 1
            return ligand
    return read_ligand(path)


def _output(result, path):
    """Validate every pointer and dimension before passing one pose to ctypes."""
    ligand = result.ligand
    if (not isinstance(ligand, _WindowLigand) or result.flex is not None
            or result.scoring is not None or len(result.poses) != 1):
        return None
    pose = result.poses[0]
    if pose.cnn_score is not None or pose.cnn_affinity is not None:
        return None
    raw = getattr(ligand, "_raw", None)
    coords = pose.coords
    if (not isinstance(raw, bytes) or not 0 < len(raw) < _MAX_BYTES
            or not isinstance(coords, np.ndarray) or coords.dtype != np.float32
            or coords.shape != (len(ligand.coords), 3) or not 1 <= len(coords) <= 64
            or not coords.flags.c_contiguous or not coords.flags.aligned):
        return None
    # The public record lists are mutable. Honor edits after materialization.
    if ("lines" in vars(ligand) and ligand.lines != raw.decode("ascii").splitlines()
            or "atom_lines" in vars(ligand) and ligand.atom_lines != ligand._atom_rows.tolist()):
        return None
    name = _path(path)
    if name is None:
        return None
    header = (f"MODEL {1:>8}{os.linesep}REMARK VINA RESULT: {pose.affinity:9.3f} "
              f"{pose.rmsd_lower:9.3f} {pose.rmsd_upper:9.3f}{os.linesep}").encode("ascii")
    return name, raw, header, coords


def host_save_many(block, metrics=None):
    """Emit exclusive top poses with one native call per bounded group.

    Each (source, path, result) gets status 1 for success, 0 to request Python
    fallback, or a negative value for a file error. Cleanup is handled natively.
    Only successful writes are included in host_writes.
    """
    statuses = [0] * len(block)
    lib = _library()
    if lib is None:
        return statuses
    for start in range(0, len(block), _WINDOW):
        slots, entries = [], []
        for index, (_, path, result) in enumerate(block[start:start + _WINDOW], start):
            entry = _output(result, path)
            if entry is not None:
                slots.append(index)
                entries.append(entry)
        if not entries:
            continue
        # Retain all bytes and NumPy array owners while CDLL releases the GIL.
        names, raw, headers, arrays = zip(*entries)
        n = len(entries)
        codes = (ct.c_int * n)()
        lib.emit_many(n, (_PATH * n)(*names), (ct.c_char_p * n)(*raw),
                      (ct.c_int * n)(*map(len, raw)), (ct.c_char_p * n)(*headers),
                      (ct.c_void_p * n)(*(a.ctypes.data for a in arrays)),
                      (ct.c_int * n)(*map(len, arrays)), codes)
        for index, code in zip(slots, codes, strict=True):
            statuses[index] = code
    if metrics is not None:
        metrics["host_writes"] = metrics.get("host_writes", 0) + statuses.count(1)
    return statuses


def host_save(result, path, metrics=None):
    """Write a single exclusive pose or decline it before creating the file."""
    lib = _library()
    if lib is None:
        return False
    entry = _output(result, path)
    if entry is None:
        return False
    name, raw, header, coords = entry
    status = lib.emit_top(name, raw, len(raw), header, coords.ctypes.data, len(coords))
    if status < 0:
        raise OSError(f"Could not create or finish {path}")
    if metrics is not None:
        metrics["host_writes"] = metrics.get("host_writes", 0) + status
    return bool(status)
