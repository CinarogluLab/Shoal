"""Compare OpenCL rigid Vina refinement with and without the optimized projection."""

from pathlib import Path
from unittest import TestCase

import numpy as np

from shoal import cli, engine
from shoal.structure import Ligand


def _chain(atoms, torsions, active):
    """Keep scoring atoms in both halves, with non-scoring atoms in the middle."""
    i = np.arange(atoms)
    xyz = np.stack((1.6 * np.sin(i), 1.6 * np.cos(i), i * 0.4), axis=1).astype(np.float32)
    types = (i % 10).astype(np.int32)
    types[14:14 + atoms - active] = -1
    bonds = np.arange(1, torsions + 1, dtype=np.int32)
    if torsions:
        bonds[-1] = atoms - 3
    return Ligand(coords=xyz, types=types, axes=np.stack((bonds, bonds + 1), axis=1),
                  affected=i[None, :] > bonds[:, None], pivot=xyz[:2].mean(axis=0),
                  peers=[np.flatnonzero((abs(i - k) > 3) & (types >= 0)).tolist()
                         if types[k] >= 0 else [] for k in i],
                  normalization=1., lines=[], atom_lines=[])


class TestOpenCLRefinement(TestCase):
    def test_rigid_projection(self):
        try:
            available = engine.devices()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        if not available:
            self.skipTest("No OpenCL GPU")
        example = Path(__file__).resolve().parents[1] / "examples" / "1iep"
        box = cli.read_box(example / "box.txt")
        session = engine.DockingSession(example / "receptor.pdbqt", *box, backend="opencl")
        option = "-DSHOAL_CL_RIGID"
        self.assertEqual(session._cl_rigid, option in session._build_options)
        # Share maps, device and context, but compile distinct programs for the
        # 48-atom shape. fork_queue normally shares its program cache too.
        reference = session.fork_queue()
        reference._programs = reference._programs.copy()
        reference._cl_rigid = False
        session._cl_rigid = True
        reference._build_options = [x for x in session._build_options if x != option]
        session._build_options = [*reference._build_options, option]

        cases = [(32, 12, 30), (33, 0, 32), (34, 4, 31), (37, 8, 29),
                 (40, 9, 31), (40, 12, 40), (48, 12, 48)]
        ligands = [_chain(*case) for case in cases]
        rng = np.random.default_rng(42)
        # The reference splits this uneven batch across two direct launches.
        starts = [session._initial_states(rng, 43 - j, ligand)
                  for j, ligand in enumerate(ligands)]
        batch = session._batch_buffers(ligands)
        for exact in (False, True):
            args = (54, 0.13, True) if exact else (60, 0.38, False)
            actual = session._relax_many(starts, ligands, batch, *args)
            expected = reference._relax_many(starts, ligands, batch, *args)
            for j, ligand in enumerate(ligands):
                with self.subTest(case=cases[j], exact=exact, batched=True):
                    self._compare(session, actual[j], expected[j])
                with self.subTest(case=cases[j], exact=exact, batched=False):
                    single = starts[j], ligand, session._ligand_buffers(ligand)
                    self._compare(session, session._relax(*single, *args),
                                  reference._relax(*single, *args))

    def _compare(self, session, actual, expected):
        for a, b in ((actual.states, expected.states), (actual.scores, expected.scores),
                     (session._coordinates(actual), session._coordinates(expected))):
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))

    def test_throughput_refresh(self):
        """An unaligned population only changes that ligand's grid schedule."""
        try:
            available = engine.devices()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        if not available:
            self.skipTest("No OpenCL GPU")
        example = Path(__file__).resolve().parents[1] / "examples" / "1iep"
        session = engine.DockingSession(example / "receptor.pdbqt", *cli.read_box(example / "box.txt"))
        session._build_options = [*session._build_options, "-DSHOAL_CL_THROUGHPUT"]
        # Force the 12-torsion kernel to get the same butterfly sum with
        # full evaluations. Both versions share the receptor maps.
        full = session.fork_queue()
        full._shape_for = lambda atoms, torsions: (32, 12)
        ligand = _chain(32, 8, 29)
        rng = np.random.default_rng(45)
        starts = [session._initial_states(rng, n, ligand) for n in (16, 13, 24)]
        ligands = [ligand] * len(starts)
        buffers = session._batch_buffers(ligands)
        one = session._ligand_buffers(ligand)
        for args in ((60, 0.38, False), (54, 0.13, True)):
            grouped = session._relax_many(starts, ligands, buffers, *args)
            reference = full._relax_many(starts, ligands, buffers, *args)
            for initial, got, exact in zip(starts, grouped, reference, strict=True):
                with self.subTest(poses=len(initial), direct=args[2]):
                    self._compare(session, got, session._relax(initial, ligand, one, *args))
                    if not args[2] and len(initial) % 8:
                        self._compare(session, got, exact)
                    else:
                        self.assertFalse(np.array_equal(got.states, exact.states))
