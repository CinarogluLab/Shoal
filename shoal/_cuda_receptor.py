"""CUDA preparation of the two contact lists for streamed rigid Vina.

The grid builder reads receptor indices. Final refinement instead reads a
contiguous block of coordinates and Vina parameters per cell, eliminating
a second load through the index array. Both lists preserve receptor order.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import _cuda_backend as cuda
from . import structure


def _module(session, name):
    """Keep a compiled helper module alive for the lifetime of this context."""
    ctx = session.context
    ctx.activate()
    flags = [f"--gpu-architecture={ctx.device.architecture}".encode(), b"--std=c++14"]
    source = Path(__file__).with_name(name).read_text(encoding="utf-8")
    binary = cuda._compile(source, flags)
    module = cuda._checked(cuda.driver.cuModuleLoadData(binary))
    ctx.modules.append(module)
    return SimpleNamespace(module=module, warps=1)


def _atom_type(kind, neighbors):
    """Apply the same Vina type rules as structure._types to neighbor flags."""
    if kind in structure._CARBONS:
        return neighbors & 1
    if kind in ("N", "NA", "O", "OA"):
        base = 2 if kind.startswith("N") else 6
        return base + int(bool(neighbors & 2)) + 2 * int(kind.endswith("A"))
    return structure._FIXED_TYPES.get(kind, 16)


def read_receptor(session, path):
    """Infer bonds before cropping. Use the CPU if a neighbor list overflows."""
    from .engine import _pack4

    xyz, kinds, _ = structure._read_rigid_atoms(path)
    n = len(xyz)
    if n > 32000:
        return structure.read_receptor(path)
    program = _module(session, "receptor_bonds.cuh")
    scan = cuda.Kernel(program, "candidates")
    classify = cuda.Kernel(program, "classify")
    radii = np.asarray([structure._COVALENT.get(k, 1.75) for k in kinds], np.float64)
    ignore = structure._CARBONS | structure._HYDROGENS | structure._OTHER_METALS
    flags = np.asarray([int(k not in ignore) + 2 * int(k == "HD") for k in kinds], np.uint32)
    candidates = cuda.Buffer(session.context, 0, size=n * 64 * 4)
    sizes = cuda.Buffer(session.context, 0, size=n * 4)
    args = (
        session.queue,
        (n * 32,),
        (128,),
        session._read_buffer(_pack4(xyz)),
        session._read_buffer(radii),
        np.int32(n),
        candidates,
        sizes,
    )
    scan(*args)
    out = cuda.Buffer(session.context, 0, size=n * 4)
    classify(*args, session._read_buffer(flags), out)
    neighbors = np.empty(n, np.uint32)
    cuda.enqueue_copy(session.queue, neighbors, out)
    if np.any(neighbors > 3):
        return structure.read_receptor(path)
    types = np.array(
        [_atom_type(k, f) for k, f in zip(kinds, neighbors.tolist(), strict=True)], np.int32
    )
    valid = types >= 0
    if not valid.any():
        raise ValueError("No receptor heavy atoms")
    return structure.Receptor(xyz[valid], types[valid])


def _records(coords, types):
    """Pack lossless radius bits and three Vina flags into the fourth float."""
    from .engine import _pack4

    # Matches RADII in docking.cl. Set the flags for the complementary
    # ligand type, so one bitwise AND tests hydrophobic and H-bond pairs.
    radii = np.array(
        [1.9, 1.9, 1.8, 1.8, 1.8, 1.8, 1.7, 1.7, 1.7, 1.7, 2, 2.1, 1.5, 1.8, 2, 2.2, 1.2], np.float32
    )
    flags = np.array([1, 0, 0, 2, 4, 6, 0, 2, 4, 6, 0, 0, 1, 1, 1, 1, 2], np.uint32)
    result = _pack4(coords, types)
    result.view(np.uint32)[:, 3] = (radii[types].view(np.uint32) - 0x3F000000) | (flags[types] << 25)
    return result


def _build(session, program, coords, types, bounds, *, packed):
    """Compact a cell-by-atom bit matrix using stable per-warp prefix counts."""
    counts, low, high = bounds
    nt, n = len(low), len(coords)
    words = (n + 31) // 32
    if nt * words >= 2**30:
        raise ValueError("Receptor tile mask exceeds the supported size")
    mask = cuda.Kernel(program, "tilemask")
    pack = cuda.Kernel(program, "tilepack")
    bits = cuda.Buffer(session.context, 0, size=nt * words * 4)
    sizes = cuda.Buffer(session.context, 0, size=nt * 4)
    launch = (session.queue, (nt * 32,), (128,))
    mask(
        *launch,
        session._receptor,
        session._read_buffer(low),
        session._read_buffer(high),
        bits,
        sizes,
        np.int32(nt),
        np.int32(n),
        np.int32(words),
        np.float32(64.001),
    )
    host = np.empty(nt, np.int32)
    cuda.enqueue_copy(session.queue, host, sizes)
    if host.sum(dtype=np.int64) > np.iinfo(np.int32).max:
        raise ValueError("Too many receptor tile contacts")
    offsets = np.zeros(nt + 1, np.int32)
    np.cumsum(host, out=offsets[1:])
    size = max(1, int(offsets[-1]))
    indices = cuda.Buffer(session.context, 0, size=4 * size if not packed else 4)
    records = cuda.Buffer(session.context, 0, size=16 * size if packed else 16)
    off = session._read_buffer(offsets)
    source = session._read_buffer(_records(coords, types)) if packed else session._receptor
    pack(*launch, source, bits, off, indices, records, np.int32(nt), np.int32(words), np.int32(packed))
    return counts, off, records if packed else indices


def build_tiles(session, coords, types, origin, dims, spacing):
    """Use five grid points per map tile and four per direct-contact tile."""
    from .engine import _tile_bounds, _TILE

    program = _module(session, "receptor_tiles.cuh")
    grid = _build(
        session, program, coords, types, _tile_bounds(origin, dims, spacing, _TILE), packed=False
    )
    direct = _build(
        session, program, coords, types, _tile_bounds(origin, dims, spacing, 4), packed=True
    )
    return grid, direct
