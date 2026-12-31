"""Check every output of the packed 32x12 CUDA refinement against 48x12."""

from contextlib import ExitStack
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from shoal import cli, engine
from shoal._cuda_pipeline import _Lane, _Stream
from shoal.structure import Ligand


def _chain(atoms, torsions):
    """Synthetic nested rotations, including a peer in bit 31 for the 32-atom case."""
    i = np.arange(atoms)
    xyz = np.stack([1.4 * np.sin(i), 1.4 * np.cos(i), i * 0.4], axis=1).astype(np.float32)
    j = np.arange(1, torsions + 1, dtype=np.int32)
    axes = np.stack([j, j + 1], axis=1)
    return Ligand(coords=xyz, types=(i % 10).astype(np.int32), axes=axes,
                  affected=i[None, :] > j[:, None], pivot=xyz[:2].mean(axis=0),
                  peers=[np.flatnonzero(abs(i - k) > 3).tolist() for k in i],
                  normalization=1., lines=[], atom_lines=[])


class TestPackedRefinement(TestCase):
    def test_extended_torsions(self):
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
                lane = _Lane(session, stream, {}, search, 42, throughput=throughput)
                for t in range(9, 13):
                    ligand = _chain(32 if t % 2 == 0 else 27, t)
                    buffers, peers = lane._geometry_buffers([ligand])
                    # Aligned grid, grid with a tail, and both final refinement cases.
                    for count, exact in [(16, False), (13, False), (16, True), (13, True)]:
                        with self.subTest(throughput=throughput, torsions=t, count=count, exact=exact):
                            self.compare_pass(lane, ligand, buffers, peers, count, exact)

    def compare_pass(self, lane, ligand, buffers, peers, count, exact):
        n, t = len(ligand.coords), len(ligand.axes)
        initial = lane._starts([7 + t], [count])
        self.assertEqual(lane._shape_for(n, t), (32, 12))
        outputs = []
        for shape in [(32, 12), (48, 12)]:
            with patch.object(lane, "_shape_for", return_value=shape):
                batch = lane._launch([ligand], buffers, peers, initial, [count],
                                     0.13 if exact else 0.38, exact=exact)
            arrays = []
            for buffer, width in zip(batch[2:], (7 + t, 2, n * 4), strict=True):
                arr = np.empty((count, width), dtype=np.float32)
                lane._download(arr, buffer)
                self.assertTrue(np.isfinite(arr).all())
                arrays.append(arr)
            outputs.append(arrays)
        for actual, expected in zip(*outputs, strict=True):
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
