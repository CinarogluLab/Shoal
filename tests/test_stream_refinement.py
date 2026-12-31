"""Guard the shape dispatch, input order, CUDA vector ABI and rigid Vina preparation."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shoal import _stream_cli, cli
from shoal._cuda_pipeline import _full_grid
from shoal.engine import DockingSession, _tiles


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "1iep"


def _packed_session():
    """Exercise the real shape selector without opening a GPU device."""
    session = DockingSession.__new__(DockingSession)
    session.shapes = True
    session._flex = None
    session._stream_contacts = object()
    return session


def test_packed_shape_boundaries():
    session = _packed_session()
    assert session._shape_for(32, 8) == (32, 8)
    for torsions in range(9, 13):
        assert session._shape_for(27, torsions) == (32, 12)
        assert session._shape_for(32, torsions) == (32, 12)
        assert session._shape_for(33, torsions) == (48, 12)
    assert session._shape_for(32, 13) == (32, 16)
    session.shapes = False
    assert session._shape_for(32, 12) == (128, 32)


def test_unpacked_shape_fallback():
    session = _packed_session()
    session._stream_contacts = None
    assert session._shape_for(32, 8) == (32, 8)
    assert session._shape_for(32, 9) == (32, 12)
    assert session._shape_for(32, 12) == (32, 12)


@pytest.mark.parametrize(
    ("shape", "counts", "limit", "exact", "eligible"),
    [
        ((32, 8), [512, 336], 512, False, True),
        ((32, 12), [512, 336], 512, False, True),
        ((32, 12), [512, 335], 512, False, False),
        ((32, 12), [48], 512, True, False),
        ((40, 12), [512, 336], 512, False, True),
        ((40, 12), [512, 335], 512, False, False),
        ((48, 12), [512], 512, False, True),
        ((32, 12), [512], 512, False, True),
        ((48, 8), [512], 512, False, True),
        ((64, 16), [512], 512, False, True),
        ((64, 12), [511], 512, False, False),
        ((96, 24), [512], 512, False, True),
        ((128, 32), [512], 512, False, True),
        ((128, 32), [512], 512, True, False),
        ((160, 48), [512], 512, False, False),
        ((32, 8), [512, 335], 512, False, False),
        ((32, 8), [512], 511, False, False),
        ((32, 8), [48], 512, True, False),
    ],
)
def test_grid_dispatch(shape, counts, limit, exact, eligible):
    """Never execute a full-block barrier in a partial warp group."""
    assert _full_grid(shape, counts, limit, exact) == eligible


def test_preserve_shape_tails(monkeypatch):
    """Carry partial batches of each shape across two read boundaries."""
    jobs = [(i, i) for i in range(1031)]
    sizes = [(32, 8), (32, 9), (33, 9)]

    def read(window):
        """Interleave the three shapes across both dispatch boundaries."""
        pairs = (sizes[i % len(sizes)] for i, _ in window)
        return [SimpleNamespace(coords=range(n), axes=np.zeros((t, 2), np.int32),
                                types=np.zeros(n, np.int32)) for n, t in pairs]

    session = _packed_session()
    monkeypatch.setattr(_stream_cli, "_read_window", read)
    with ThreadPoolExecutor(max_workers=2) as reader:
        first = reader.submit(read, jobs[:512])
        groups = list(_stream_cli._groups(session, jobs, reader, first, {}, 64))
    assert sorted(index for group in groups for _, index, _ in group) == list(range(len(jobs)))
    assert all(len({index % len(sizes) for _, index, _ in group}) == 1 for group in groups)
    assert sorted(map(len, groups)) == [23, 24, 24] + [64] * 15


def test_cuda_argument_layout():
    """Keep scalar packing and buffer permissions identical across backends."""
    pytest.importorskip("cuda.bindings")
    import pyopencl as cl
    from shoal import _cuda_backend as cu

    for method in ("make_int4", "make_float4"):
        args = (1, -2, 3, 55)
        expected = getattr(cl.cltypes, method)(*args)
        assert expected.tobytes() == getattr(cu.cltypes, method)(*args).tobytes()
    for flag, value in vars(cu.mem_flags).items():
        assert getattr(cl.mem_flags, flag) == value


def test_receptor_preparation():
    """Check GPU typing, tile indices and direct-contact record order against CPU references."""
    pytest.importorskip("cuda.bindings")
    from shoal import _cuda_backend as cu, _cuda_receptor as gpu
    from shoal.engine import _tile_bounds
    from shoal.structure import read_receptor

    if not cli.devices("cuda"):
        pytest.skip("Needs a CUDA GPU")
    center, size = cli.read_box(EXAMPLE / "box.txt")
    path = EXAMPLE / "receptor.pdbqt"
    session = DockingSession(path, center, size, backend="cuda", warp_reduce=True)
    cpu = read_receptor(path)
    device = gpu.read_receptor(session, path)
    np.testing.assert_array_equal(device.coords, cpu.coords)
    np.testing.assert_array_equal(device.types, cpu.types)
    xyz, types = cpu.coords[:73], cpu.types[:73]
    from shoal.engine import _pack4

    session._receptor = session._read_buffer(_pack4(xyz, types))
    origin = xyz.mean(axis=0).astype(np.float32) - 4
    dims, spacing = np.array([17, 19, 21], np.int32), 0.5
    roots = gpu.build_tiles(session, xyz, types, origin, dims, spacing)
    for width, (shape, offsets, entries) in zip((5, 4), roots, strict=True):
        counts, low, high = _tile_bounds(origin, dims, spacing, width)
        np.testing.assert_array_equal(shape, counts)
        if width == 5:
            _, prefix, ids = _tiles(xyz, origin, dims, spacing)
            expected = ids
        else:
            ids = []
            for lo, hi in zip(low, high, strict=True):
                delta = np.maximum(0, np.maximum(lo - xyz, xyz - hi))
                ids.append(np.flatnonzero(np.einsum("ij,ij->i", delta, delta) <= 64.001))
            prefix = np.cumsum([0, *map(len, ids)], dtype=np.int32)
            expected = gpu._records(xyz, types)[np.concatenate(ids)]
        actual, records = np.empty_like(prefix), np.empty_like(expected)
        cu.enqueue_copy(session.queue, actual, offsets)
        np.testing.assert_array_equal(actual, prefix)
        cu.enqueue_copy(session.queue, records, entries)
        np.testing.assert_array_equal(records, expected)


def test_stale_read_window(tmp_path, monkeypatch):
    """Discard data from a speculative read if the input was replaced or reordered."""
    from concurrent.futures import Future
    from shoal import _prefetch

    inputs = [tmp_path / f"{i}.pdbqt" for i in range(2)]
    for ligand in inputs:
        ligand.write_text("first")
    hint = Future()
    hint.set_result(([str(p) for p in inputs], [_prefetch._stamp(p) for p in inputs], ["A", "B"]))
    monkeypatch.setattr(_prefetch, "hint", hint)

    def fallback(paths):
        """Record which files the standard read would open."""
        return [p.name for p, _ in paths]

    assert _prefetch.consume(inputs, fallback) == ["A", "B"]
    assert _prefetch.consume(inputs[::-1], fallback) == ["1.pdbqt", "0.pdbqt"]
    inputs[0].write_text("second version")
    assert _prefetch.consume(inputs, fallback) == ["0.pdbqt", "1.pdbqt"]


def test_directory_planner(tmp_path):
    """Plan a new directory in index order, respecting existing-output checks."""
    source = tmp_path / "library"
    dest = tmp_path / "results"
    source.mkdir()
    for name in ["b", "a"]:
        (source / f"{name}.pdbqt").write_text("input")
    args = cli._parser().parse_args(["--ligand-dir", str(source), "--out-dir", str(dest)])
    jobs, summary = _stream_cli._plan(args, lambda paths: None)
    assert [Path(p).name for p, _ in jobs] == ["a.pdbqt", "b.pdbqt"]
    assert [Path(p).name for _, p in jobs] == ["a_out.pdbqt", "b_out.pdbqt"]
    assert summary == dest / "scores.csv"
    Path(jobs[0][1]).write_text("preserve")
    with pytest.raises((ValueError, FileExistsError)):
        _stream_cli._plan(args, lambda paths: None)
    assert Path(jobs[0][1]).read_text() == "preserve"
    args.out_dir = source
    with pytest.raises(ValueError, match="separate"):
        _stream_cli._plan(args, lambda paths: None)


def test_compact_atom_limits_and_pivots():
    """Fall back for a whole group if even one ligand cannot be packed."""
    from shoal._cuda_pipeline import _compact_group

    def ligand(n, count, pivot):
        types = np.full(n, -1, dtype=np.int32)
        types[-count:] = 0
        return SimpleNamespace(coords=range(n), types=types, axes=np.array([[pivot, n - 1]]))

    valid = ligand(40, 32, 8)
    assert _compact_group([valid, ligand(33, 31, 2)])
    assert not _compact_group([valid, ligand(40, 33, 8)])
    assert not _compact_group([valid, ligand(41, 32, 10)])
    assert not _compact_group([valid, ligand(40, 32, 7)])


@pytest.mark.parametrize(
    "atoms,torsions,expected",
    [(16, 0, (32, 8)), (32, 8, (32, 8)), (32, 9, (32, 12)),
     (32, 13, (32, 16)), (33, 8, (48, 8)), (48, 11, (48, 12)),
     (48, 16, (48, 16)), (49, 8, (64, 8)), (64, 12, (64, 12)),
     (64, 16, (64, 16)), (65, 4, (96, 8)), (27, 17, (32, 24)),
     (96, 24, (96, 24)), (97, 25, (128, 32)), (70, 32, (96, 32)),
     (128, 32, (128, 32))],
)
def test_packed_stream_shape(atoms, torsions, expected):
    """Packing changes storage, never ligand limits or the small-pose force policy."""
    from shoal.engine import DockingSession

    session = object.__new__(DockingSession)
    session._flex = None
    session.shapes = True
    assert session._shape_for(atoms, torsions) == expected
    assert (expected == (32, 8)) == (atoms <= 32 and torsions <= 8)
    session.shapes = False
    assert session._shape_for(atoms, torsions) == (128, 32)


def test_independent_shape_groups(monkeypatch):
    """Split compact high-torsion ligands from larger low-torsion neighbors."""
    from shoal.engine import DockingSession

    session = object.__new__(DockingSession)
    session.shapes, session._flex, session._stream_contacts = True, None, None
    jobs = [(i, i) for i in range(1031)]
    def read(window):
        """Interleave two sizes that used to share the same batch."""
        return [SimpleNamespace(coords=range(32 if i % 2 else 40),
                                axes=range(11 if i % 2 else 7)) for i, _ in window]
    monkeypatch.setattr(_stream_cli, "_read_window", read)
    with ThreadPoolExecutor(max_workers=2) as reader:
        first = reader.submit(read, jobs[:512])
        groups = list(_stream_cli._groups(session, jobs, reader, first, {}, 64))
    assert sorted(i for g in groups for _, i, _ in g) == list(range(len(jobs)))
    assert all(len({i % 2 for _, i, _ in g}) == 1 for g in groups)
    assert sorted(len(g) for g in groups if len(g) != 64) == [3, 4]


@pytest.mark.parametrize("flexible,max_atoms,max_torsions", [(False, 128, 32), (True, 256, 96)])
def test_storage_bounds(flexible, max_atoms, max_torsions):
    '''Cover the Cartesian product, including 2nd and 3rd torsion mask words.'''
    from shoal.engine import _pose_shape

    atoms = [32, 48, 64, 96, 128, 160, 192, 224, 256]
    torsions = [8, 12, 16, 24, 32, 48, 64, 80, 96]
    for n in range(1, max_atoms + 1):
        for t in range(max_torsions + 1):
            assert _pose_shape(n, t, flexible) == (
                next(a for a in atoms if a >= n), next(k for k in torsions if k >= t))
    for n, t in ((max_atoms + 1, 0), (1, max_torsions + 1)):
        with pytest.raises(ValueError, match="outside"):
            _pose_shape(n, t, flexible)


def test_flex_neighborhoods():
    '''Recover each original neighbor list including empty, nonmonotone and partial tiles.'''
    from shoal.engine import _pack4, _sidechain_tiles

    rng = np.random.default_rng(15)
    rigid = SimpleNamespace(coords=rng.normal(size=(71, 3)), types=np.arange(71) % 14)
    contacts = [rng.permutation(71)[:(i * 11) % 52] for i in range(69)]
    meta, packed = _sidechain_tiles(SimpleNamespace(rigid=rigid, rigid_neighbors=contacts))
    raw = _pack4(rigid.coords, rigid.types)
    assert sorted(meta[:, 0]) == list(range(len(contacts)))
    for atom, first, end in meta:
        np.testing.assert_array_equal(packed[first:end:32], raw[contacts[atom]])


def test_compact_buckets_across_read_windows(monkeypatch):
    '''One unscored pivot or extra scored atom must not demote adjacent ligands.'''
    session = _packed_session()
    jobs = [(i, i) for i in range(1033)]

    def read(chunk):
        values = []
        for i, _ in chunk:
            n = 38
            types = np.zeros(n, np.int32)
            axes = np.tile([0, 1], (6 if i % 2 else 10, 1))
            if i % 3 != 2:
                types[-6:] = -1
            if i % 3 == 1:
                axes[0, 0] = n - 1
            values.append(SimpleNamespace(coords=range(n), axes=axes, types=types))
        return values

    monkeypatch.setattr(_stream_cli, "_read_window", read)
    with ThreadPoolExecutor(2) as reader:
        first = reader.submit(read, jobs[:512])
        groups = list(_stream_cli._groups(session, jobs, reader, first, {}, 64))
    assert sorted(i for g in groups for _, i, _ in g) == list(range(len(jobs)))
    for group in groups:
        # Only category zero can enter the compact kernel, including across the
        # boundary between the 0–8 and 9–12 torsion bands.
        assert len({i % 3 == 0 for _, i, _ in group}) == 1
        assert len(group) <= 64
    compact = [g for g in groups if g[0][1] % 3 == 0]
    assert [len(g) for g in compact] == [64] * 5 + [25]
    # Windows start sorted by size. Only batches spanning a size boundary mix bands.
    assert any({len(x.axes) for x, _, _ in g} == {6, 10} for g in compact)
    assert sum(len(x.axes) == 6 for g in compact for x, _, _ in g) == 172
