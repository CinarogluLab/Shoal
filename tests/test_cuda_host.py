"""CPU-only checks for the optional native host library and Python fallbacks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from shoal import _cuda_host as native, structure
from shoal.engine import Pose, Result


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SMALL = EXAMPLES / "p69.pdbqt"
NESTED = EXAMPLES / "1iep" / "ligand.pdbqt"
requires_dll = pytest.mark.skipif(
    not native.supported_platform() or not native._DLL.is_file(),
    reason="Build the optional native library with python scripts/build_cuda_host.py",
)


def _atom(serial, kind="C"):
    """Make a fixed-width input with a distinct position for each serial."""
    return (f"HETATM{serial:5d}  C   UNL     1    {serial*1.5:8.3f}   0.000   0.000"
            f"  1.00  0.00     0.000 {kind}\n")


def _chain(n, t):
    """Use nested branches to reach the highest atom and torsion bits."""
    root = n - t
    lines = ["ROOT\n", *(_atom(i) for i in range(1, root + 1)), "ENDROOT\n"]
    for i in range(root, n):
        lines.extend((f"BRANCH {i} {i+1}\n", _atom(i + 1)))
    lines.extend(f"ENDBRANCH {i} {i+1}\n" for i in reversed(range(root, n)))
    return "".join(lines) + f"TORSDOF {t}\n"


def _compare(ligand, path):
    """Compare both the public ligand and the dense arrays used by CUDA packing."""
    normal = structure.read_ligand(path)
    assert isinstance(ligand, structure.Ligand)
    assert not hasattr(normal, "_fast_peers")
    for key in ("coords", "types", "axes", "affected", "pivot"):
        a, b = getattr(ligand, key), getattr(normal, key)
        assert (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())
    for key in ("normalization", "peers", "lines", "atom_lines", "ad4", "smina"):
        assert getattr(ligand, key) == getattr(normal, key)
    mask = np.zeros(len(normal.coords), dtype=np.uint32)
    for k, affected in enumerate(normal.affected):
        mask[affected] |= np.uint32(1 << k)
    offsets = np.cumsum([0, *map(len, normal.peers)], dtype=np.int32)
    ids = np.asarray([j for row in normal.peers for j in row], dtype=np.int32)
    for a, b in zip(ligand._fast_peers, (mask, offsets, ids), strict=True):
        assert a.flags.c_contiguous
        np.testing.assert_array_equal(a, b, strict=True)


def test_regular_reader_never_loads_native(monkeypatch):
    """Importing or using the regular structure path must not probe the DLL."""
    monkeypatch.setattr(native, "_library", lambda: pytest.fail("unexpected DLL load"))
    assert type(structure.read_ligand(SMALL)) is structure.Ligand
    assert not structure.host_eligible(backend="opencl")
    assert not structure.host_eligible(scoring="ad4")
    assert not structure.host_eligible(flex=True)


def test_without_library(monkeypatch, tmp_path):
    """All unsupported calls leave normal diagnostics and output to Python."""
    monkeypatch.setattr(native, "_library", lambda: None)
    assert not structure.host_available()
    assert structure.host_window([(SMALL, None)]) == [None]
    assert structure.host_window([]) == []
    assert type(structure.read_compact(SMALL)) is structure.Ligand
    path = tmp_path / "pose"
    assert structure.host_save_many([(SMALL, path, None)]) == [0]
    assert not structure.host_save(None, path)
    assert not path.exists()


@requires_dll
def test_window_and_compact_match_python(tmp_path, monkeypatch):
    """Cover mixed root sizes, case-sensitive types, both masks and window splits."""
    assert structure.host_eligible()
    assert callable(structure._host.emit_many)
    monkeypatch.setattr(native, "_WINDOW", 2)
    chain = tmp_path / "chain.pdbqt"
    chain.write_bytes(_chain(64, 32).encode())
    rigid = tmp_path / "rigid-Âµ.pdbqt"
    atoms = "".join(_atom(i, k) for i, k in enumerate(sorted(structure._CANONICAL), 1))
    rigid.write_bytes(("ROOT\n" + atoms + "ENDROOT\nTORSDOF 0").replace("\n", "\r\n").encode())
    paths = [rigid, SMALL, NESTED, chain]
    metrics = {}
    results = structure.host_window([(p, None) for p in paths], metrics)
    for path, ligand in zip(paths, results, strict=True):
        assert "peers" not in vars(ligand)
        _compare(ligand, path)
        _compare(structure.read_compact(path, metrics), path)
    assert metrics == {"host_loads": 4, "native_reads": 4}
    assert results[-1]._fast_peers[0][-1] == 0xffffffff


@requires_dll
def test_window_rejects_malformed_records(tmp_path):
    """Invalid inputs must reach the original parser, including its line diagnostics."""
    text = _chain(2, 1)
    bad = [
        _chain(34, 33), text.replace("1 2", "1 2147483648"),
        text.replace("1 2", "1 -2147483648"), text.replace("1 2", "1 64"),
        text.replace("ENDBRANCH 1 2", "ENDBRANCH 1 3"), text.replace("3.000", "1.500"),
        text.replace("1.500", "  NaN"), text.replace("1.500", "  inf"),
        text.replace("1.500", "1.5x0"), text.replace("0 C\n", "0 XX\n"),
        text.replace("0 C\n", "0 H\n"), text.replace("TORSDOF 1", "TORSDOF -1"),
        text.replace("    2  C", "    1  C"), text + "BAD\n", text + "\0",
    ]
    paths = []
    for i, sample in enumerate(bad):
        path = tmp_path / str(i)
        path.write_bytes(sample.encode())
        paths.append(path)
    assert structure.host_window([(p, None) for p in paths]) == [None] * len(paths)
    for path in paths:
        with pytest.raises(ValueError) as old:
            structure.read_ligand(path)
        with pytest.raises(ValueError) as new:
            structure.read_compact(path)
        assert str(new.value) == str(old.value)


@requires_dll
def test_fallback_slots_and_file_size_boundaries(tmp_path):
    """Preserve positions for missing files, non-ASCII, oversized and unusual records."""
    valid = _chain(1, 0)
    paths = [tmp_path / "missing", str(SMALL) + "\0other"]
    samples = [_chain(65, 0), "REMARK Âµ\n" + valid, "USER extra\n" + valid,
               valid.replace("\n", "\r")]
    for size in (8191, 8192, 65535, 65536):
        samples.append(valid + "REMARK ".ljust(size - len(valid)))
    for i, text in enumerate(samples):
        path = tmp_path / str(i)
        path.write_bytes(text.encode())
        paths.append(path)
    results = structure.host_window([(p, None) for p in paths] + [(SMALL, None)])
    assert [i for i, x in enumerate(results) if x is not None] == [6, 10]
    metrics = {}
    for path in paths[2:]:
        assert structure.read_compact(path, metrics).lines == structure.read_ligand(path).lines
    assert metrics == {"native_reads": 3}


@requires_dll
def test_exclusive_emit_and_mixed_statuses(tmp_path):
    """Match platform text bytes and report each failure independently in one batch."""
    ligand, = structure.host_window([(SMALL, None)])
    coords = ligand.coords.copy()
    coords[0] = [-0., 0.0625, -0.1875]
    pose = Pose(coords, -8.12345, 0, 0, 0.0, 0.0)
    result = Result(ligand, [pose], {})
    reference = tmp_path / "expected"
    Result(structure.read_ligand(SMALL), [pose], {}).write(reference)
    first, second, skipped = (tmp_path / name for name in ("one-Âµ", "two", "skip"))
    metrics = {}
    assert structure.host_save(result, first, metrics)
    with pytest.raises(OSError):
        structure.host_save(result, first)
    statuses = structure.host_save_many([
        (SMALL, first, result), (SMALL, skipped, replace(result, scoring="ad4")),
        (SMALL, second, result),
    ], metrics)
    assert statuses == [-1, 0, 1]
    assert metrics == {"host_writes": 2}
    assert first.read_bytes() == second.read_bytes() == reference.read_bytes()
    assert not skipped.exists()


@requires_dll
def test_writer_declines_unsafe_or_unsupported_buffers(tmp_path):
    """Reject short rows, wrong strides, nonfinite values and field overflow before opening."""
    ligand, = structure.host_window([(NESTED, None)])
    xyz = ligand.coords
    pose = Pose(xyz, -1, 0, 0, 0, 0)
    path = tmp_path / "unused"
    for coords in (xyz[:, 0].copy(), xyz[:-1], xyz[::-1], xyz.astype(np.float64),
                   np.full_like(xyz, np.inf), np.full_like(xyz, 10000)):
        assert not structure.host_save(Result(ligand, [replace(pose, coords=coords)], {}), path)
    for poses in ([pose, pose], [replace(pose, cnn_score=1.0)], [replace(pose, cnn_affinity=0.0)]):
        assert not structure.host_save(Result(ligand, poses, {}), path)
    assert not structure.host_save(Result(ligand, [pose], {}, flex=True), path)
    assert not structure.host_save(Result(ligand, [pose], {}), str(path) + "\0suffix")
    ligand.lines.append("REMARK changed")
    assert not structure.host_save(Result(ligand, [pose], {}), path)
    assert not path.exists()


@requires_dll
def test_concurrent_exclusive_writes(tmp_path):
    """Only one thread can publish the destination. No temp files should remain."""
    ligand = structure.read_compact(SMALL)
    pose = Pose(ligand.coords.copy(), -7.5, 0, 0, 0, 0)
    result = Result(ligand, [pose], {})
    dest = tmp_path / "shared.pdbqt"

    def publish(_):
        return structure.host_save_many([(SMALL, dest, result)])[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sorted(pool.map(publish, range(16))) == [-1] * 15 + [1]
    assert list(tmp_path.iterdir()) == [dest]
    reference = tmp_path / "reference"
    result.write(reference)
    assert dest.read_bytes() == reference.read_bytes()


@requires_dll
@pytest.mark.skipif(sys.platform != "linux", reason="Linux filesystem API")
def test_linux_file_handling(tmp_path):
    """Exercise raw filesystem bytes, a FIFO, a dangling symlink and Linux LF output."""
    source = tmp_path / os.fsdecode(b"ligand-\xff")
    source.write_bytes(_chain(3, 1).replace("\n", "\r\n").encode())
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    missing, ligand = structure.host_window([(fifo, None), (source, None)])
    assert missing is None
    _compare(ligand, source)
    result = Result(ligand, [Pose(ligand.coords.copy(), -1, 0, 0, 0, 0)], {})
    occupied = tmp_path / "link"
    occupied.symlink_to("absent")
    dest = tmp_path / os.fsdecode(b"pose-\xfe")
    assert structure.host_save_many([(source, occupied, result), (source, dest, result)]) == [-1, 1]
    assert occupied.is_symlink() and not occupied.exists()
    ref = tmp_path / "ref"
    result.write(ref)
    assert dest.read_bytes() == ref.read_bytes()
    assert b"\r" not in dest.read_bytes()
    assert not list(tmp_path.glob(".shoal-*"))
