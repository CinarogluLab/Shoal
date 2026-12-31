"""Check packed map and atom layouts against the original CUDA kernels, including tails."""

from contextlib import ExitStack
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from shoal import cli, engine
from shoal._cuda_pipeline import _Lane, _Stream
from shoal.structure import Ligand


def _chain(atoms, torsions, scoring=None):
    """Synthetic nested rotations, including a peer in bit 31 for the 32-atom case."""
    i = np.arange(atoms)
    xyz = np.stack([1.4 * np.sin(i), 1.4 * np.cos(i), i * 0.4], axis=1).astype(np.float32)
    j = np.arange(1, torsions + 1, dtype=np.int32)
    axes = np.stack([j, j + 1], axis=1)
    types = (i % 10).astype(np.int32)
    if scoring is not None:
        # Interleave non-scoring atoms, with scoring atoms on both sides
        # of lane 31 and a torsion endpoint in the high word.
        types[np.arange(15, 15 + atoms - scoring)] = -1
        if torsions:
            axes[-1] = [atoms - 3, atoms - 2]
    return Ligand(coords=xyz, types=types, axes=axes,
                  affected=i[None, :] > j[:, None], pivot=xyz[:2].mean(axis=0),
                  peers=[np.flatnonzero((abs(i - k) > 3) & (types >= 0)).tolist()
                         if types[k] >= 0 else [] for k in i],
                  normalization=1., lines=[], atom_lines=[])


class TestPackedRefinement(TestCase):
    def test_packed_torsions(self):
        try:
            import cuda.bindings  # noqa: F401
        except ImportError:
            self.skipTest("Needs CUDA bindings")
        if not cli.devices("cuda"):
            self.skipTest("Needs a CUDA GPU")
        example = Path(__file__).resolve().parents[1] / "examples" / "1iep"
        center, size = cli.read_box(example / "box.txt")
        session = engine.DockingSession(example / "receptor.pdbqt", center, size, backend="cuda",
                                        warp_reduce=True, _stream_contacts=True)
        if session._stream_contacts is None:
            self.skipTest("Needs packed CUDA contacts")
        session.prepare_maps()
        session.context.synchronize()
        search = engine.Search(starts=512, steps=60)
        for throughput in (True, False):
            with ExitStack() as resources, ExitStack() as drains:
                stream = _Stream(session, 32 << 20, 1, resources, drains)
                reference = _Lane(session, stream, {}, search, 42, throughput=throughput)
                n = session._map_count * int(session._dims["w"])
                cells = session._api.Buffer(session.context, 0, size=n * 32)
                lane = _Lane(session, stream, {}, search, 42, throughput=throughput, cells=cells)
                lane.program.pack_cells(session.queue, (n,), (128,), session._maps, cells,
                                        session._dims, np.int32(n))
                session.context.synchronize()
                sizes = [(32 if t % 2 == 0 else 27, t) for t in range(13)]
                # Span both peer-mask words, including the last bit at atom 47.
                sizes.extend([(33, 0), (34, 5), (37, 8), (40, 9), (48, 12)])
                cases = [(n, t, None) for n, t in sizes]
                cases.extend([(33, 0, 32), (34, 5, 31), (37, 8, 29), (40, 9, 31),
                              (40, 12, 32), (40, 12, 33), (41, 12, 32)])
                # Vary the reduction tail and current torque across all eight
                # poses and partially filled blocks of the wide specialization.
                cases.extend((40, t, n) for t in (0, 8, 11) for n in (26, 27, 28, 29, 30, 31, 32))
                for n, t, scoring in cases:
                    ligand = _chain(n, t, scoring)
                    buffers, peers = lane._geometry_buffers([ligand])
                    # Aligned grid, grid with a tail, and both final refinement cases.
                    for count, exact in [(16, False), (13, False), (16, True), (13, True)]:
                        with self.subTest(fast=throughput, atoms=n, active=scoring, t=t,
                                          count=count, exact=exact):
                            self.compare_pass(lane, reference, ligand, buffers, peers, count, exact)

    def compare_pass(self, lane, reference, ligand, buffers, peers, count, exact):
        n, t = len(ligand.coords), len(ligand.axes)
        initial = lane._starts([7 + t], [count])
        shape = (32, 8 if t <= 8 else 12) if n <= 32 else (48, 12)
        self.assertEqual(lane._shape_for(n, t), shape)

        def run(target, poses, runner=reference):
            with patch.object(runner, "_shape_for", return_value=target):
                batch = runner._launch([ligand], buffers, peers, initial, [poses],
                                       0.13 if exact else 0.38, exact=exact)
            arrays = []
            for buffer, width in zip(batch[2:], (7 + t, 2, n * 4), strict=True):
                arr = np.empty((poses, width), dtype=np.float32)
                lane._download(arr, buffer)
                self.assertTrue(np.isfinite(arr).all())
                arrays.append(arr)
            return arrays

        with patch.object(lane, "_kernels_for", wraps=lane._kernels_for) as dispatch:
            actual = run(shape, count, lane)
            compact = 32 < n <= 40 and np.count_nonzero(ligand.types >= 0) <= 32
            dispatch.assert_called_once_with((40, 12) if compact else shape)
        # The 32x8 throughput schedule reuses gradients. For that schedule
        # compare the direct pass to a warp-local tail, and the aligned
        # grid pass to its generic implementation on the same initial states.
        if n > 32:
            expected = run((64, 16), count)
        elif lane._throughput and t <= 8 and exact:
            expected = run(shape, 7)
        elif lane._throughput and t <= 8 and count % 8 == 0:
            with patch("shoal._cuda_pipeline._full_grid", return_value=False):
                expected = run(shape, count)
        else:
            expected = run((64, 16), count)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a[:len(b)].view(np.uint32), b.view(np.uint32))
