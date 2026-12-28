"""Numerical and input-validation tests for the supported empirical scorers."""

from inspect import signature
from math import cos, exp, log, pi
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from shoal.autogrid import AutoGrid, MAP_TYPES
from shoal.carbohydrate import evaluate_chi, perceive_chi
from shoal.cli import _parser
from shoal.structure import read_ligand
from shoal.engine import DockingSession, Search, devices


def _map(directory, kind, values, center="0.5 0.5 0.5"):
    """Write a two-by-two-by-two AutoGrid4 fixture with the supplied node values."""
    path = directory / f"target.{kind}.map"
    header = ("GRID_PARAMETER_FILE target.gpf\nGRID_DATA_FILE target.maps.fld\n"
              "MACROMOLECULE target.pdbqt\nSPACING 1.0\nNELEMENTS 1 1 1\n"
              f"CENTER {center}\n")
    path.write_text(header + "".join(f"{value}\n" for value in values), encoding="ascii")


def _carbon(x, y=0, z=0, charge=0, kind="C"):
    """Format an atom record with a chosen position, partial charge, and type."""
    return (f"ATOM      1  C   UNL     1    {x:8.3f}{y:8.3f}{z:8.3f}"
            f"  1.00  0.00    {charge:6.3f} {kind} \n")


def _glycan():
    """Two chair-shaped rings joined by a C1 to O4 branch, with left-aligned names."""
    records = ['ROOT']

    def atom(i, name, xyz, resid):
        """Make a PDBQT atom with a four-digit residue sequence number."""
        x, y, z = xyz
        kind = 'OA' if name.startswith('O') else 'C'
        records.append(f'ATOM  {i:5d} {name:4} GLC A{resid:4d}    {x:8.3f}{y:8.3f}{z:8.3f}'
                       f'  1.00  0.00     0.000 {kind}')

    t = np.arange(6) * np.pi / 3
    ring = np.column_stack((1.4 * np.cos(t), 1.4 * np.sin(t), 0.25 * (-1.) ** np.arange(6)))
    names = ('C1', 'C2', 'C3', 'C4', 'C5', 'O5')
    for i, name in enumerate(names):
        atom(i + 1, name, ring[i], 1001)
    records.extend(['ENDROOT', 'BRANCH 1 7'])
    atom(7, 'O4', (1.65, 0, 1.64), 2001)
    for i, name in enumerate(names):
        atom(i + 8, name, ring[i] + [4.41, 0.35, 2.10], 2001)
    return '\n'.join([*records, 'ENDBRANCH 1 7', 'TORSDOF 1', ''])


class ScoringChoiceTests(unittest.TestCase):
    """Check defaults and input handling even on build hosts without a GPU."""

    def test_default_is_vina(self):
        """CLI and Python callers get Vina without setting a scorer."""
        self.assertEqual(_parser().get_default("scoring"), "vina")
        self.assertEqual(signature(DockingSession).parameters["scoring"].default, "vina")

    def test_directional_scorers_reject_flex(self):
        """Fail explicitly before launching a kernel for unsupported receptor motion."""
        for name in ("vina_xb", "vinaSH", "vina_xbsh"):
            with self.subTest(scoring=name), self.assertRaisesRegex(ValueError, "flexible receptor"):
                DockingSession("rigid.pdbqt", (0, 0, 0), (10, 10, 10), scoring=name, flex="flex.pdbqt")

    def test_linkage_perception(self):
        """Both scorers must see the linkage, even for residue numbers 1001 and 2001."""
        with TemporaryDirectory() as folder:
            path = Path(folder) / "glycan.pdbqt"
            path.write_text(_glycan(), encoding="ascii")
            ligand = read_ligand(path)
            for name in ("vina_carb", "glycotorch"):
                with self.subTest(scoring=name):
                    data = perceive_chi(ligand, name)
                    self.assertEqual(data.terms.shape, (2, 8))
                    self.assertGreater(evaluate_chi(ligand.coords, data), 0)


class AutoGridTests(unittest.TestCase):
    """Test parsing and consistency checks for AutoGrid4 map files."""

    def test_map_header_and_values(self):
        """Check the reference geometry, node order, and missing-map error."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            _map(directory, "e", range(8))
            _map(directory, "d", [0] * 8)
            maps = AutoGrid(directory / "target.maps.fld")
            self.assertEqual(maps.geometry, (1.0, (1, 1, 1), (0.5, 0.5, 0.5)))
            self.assertEqual(maps.read(MAP_TYPES.index("e")).tolist(), list(range(8)))
            with self.assertRaisesRegex(ValueError, r"Missing AutoGrid map.*target\.C\.map"):
                maps.require([MAP_TYPES.index("C")])

    def test_rejects_inconsistent_geometry_and_truncated_map(self):
        """Reject maps that disagree with the box or contain too few nodes."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            _map(directory, "e", [0] * 8)
            _map(directory, "d", [0] * 8, center="1 1 1")
            _map(directory, "C", [0] * 7)
            maps = AutoGrid(directory / "target")
            with self.assertRaisesRegex(ValueError, "geometry differs"):
                maps.read(MAP_TYPES.index("d"))
            with self.assertRaisesRegex(ValueError, "expected 8"):
                maps.read(MAP_TYPES.index("C"))


class GPUScoringTests(unittest.TestCase):
    """Compare OpenCL scores against analytically computable fixtures."""

    @classmethod
    def setUpClass(cls):
        """Skip numeric GPU tests when no OpenCL GPU is available."""
        try:
            available = devices()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        if not available:
            raise unittest.SkipTest("No OpenCL GPU")

    def test_vinardo_and_custom_vina_weights(self):
        """Check Vina and Vinardo pair energies and that zeroed weights remove contacts."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            receptor, ligand = directory / "receptor.pdbqt", directory / "ligand.pdbqt"
            receptor.write_text(_carbon(0), encoding="ascii")
            ligand.write_text("ROOT\n" + _carbon(4.5) + "ENDROOT\nTORSDOF 0\n", encoding="ascii")
            box = ((2.5, 0, 0), (10, 10, 10))
            vina = DockingSession(receptor, *box)
            vinardo = DockingSession(receptor, *box, scoring="vinardo")
            custom = DockingSession(receptor, *box, vina_weights=(0, 0, 0, 0, 0))
            expected_vina = -0.035579 * exp(-4 * 0.7**2) - 0.005156 * exp(-0.25 * 2.3**2) - 0.035069 * 0.8
            expected_vinardo = -0.045 * exp(-1.5625 * 0.5**2) - 0.035 * 0.8
            self.assertAlmostEqual(vina.score_input(ligand), expected_vina, places=6)
            self.assertAlmostEqual(vinardo.score_input(ligand), expected_vinardo, places=6)
            self.assertEqual(custom.score_input(ligand), 0.0)

    def test_ad4_interpolates_each_grid_and_uses_partial_charge(self):
        """Check AD4 map interpolation, the charge-weighted sum, and batch pose parity."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            _map(directory, "C", [-2, -6] * 4)
            _map(directory, "e", [4] * 8)
            _map(directory, "d", [-1] * 8)
            ligand = directory / "ligand.pdbqt"
            ligand.write_text("ROOT\n" + _carbon(0.25, 0.5, 0.75, -0.5) +
                              "ENDROOT\nTORSDOF 2\n", encoding="ascii")
            session = DockingSession(scoring="ad4", maps=directory / "target")
            expected = -3 - 0.5 * 4 / 1.004 - 0.5 + 2 * 0.2983
            self.assertAlmostEqual(session.score_input(ligand), expected, places=5)

            other = directory / "positive.pdbqt"
            other.write_text("ROOT\n" + _carbon(0.75, 0.5, 0.25, 0.25) +
                             "ENDROOT\nTORSDOF 0\n", encoding="ascii")
            search = Search(starts=32, steps=3, rounds=0, finalists=8, refine_steps=4)
            batched = session.dock_many([ligand, other], search=search, num_modes=1)
            for path, result in zip((ligand, other), batched, strict=True):
                expected_pose = session.dock(path, search=search, num_modes=1).poses[0]
                self.assertEqual(result.poses[0].affinity, expected_pose.affinity)
                np.testing.assert_array_equal(result.poses[0].coords, expected_pose.coords)

    def test_smina_pair_energy_and_charge_map(self):
        """Check both smina presets and grid versus direct solvation scores."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            receptor, ligand = directory / "receptor.pdbqt", directory / "ligand.pdbqt"
            receptor.write_text(_carbon(0, charge=-0.2, kind="A"), encoding="ascii")
            ligand.write_text("ROOT\n" + _carbon(4.5, charge=0.45) + "ENDROOT\nTORSDOF 0\n",
                              encoding="ascii")
            box = ((2.5, 0, 0), (10, 10, 10))
            ratio4 = (3.8 / 4.5) ** 4
            vdw = ratio4**2 - 2 * ratio4
            solvation = 0.048934 * 33.51030 * (-0.00052 - 0.00143 + 0.01097 * (0.2 + 0.45))
            solvation *= exp(-(4.5 / 7.2)**2)
            expected = {"dkoes_scoring": (0.009900 * vdw + solvation, -2.469020),
                        "dkoes_fast": (0.008962 * vdw, -2.467357)}
            for mode, (energy, offset) in expected.items():
                with self.subTest(scoring=mode):
                    session = DockingSession(receptor, *box, spacing=0.5, scoring=mode)
                    self.assertAlmostEqual(session.score_input(ligand), energy + offset, places=6)
                    prepared = session.prepare_ligand(ligand)
                    session.prepare_maps(session._types_for_maps(prepared))
                    state = np.array([[4.5, 0, 0, 0, 0, 0, 1]], dtype=np.float32)
                    candidates = session._relax(state, prepared, session._ligand_buffers(prepared), 0, 0)
                    self.assertAlmostEqual(float(candidates.scores[0, 0]), energy, places=6)

    def test_mvina_and_vinardo_smina(self):
        """Check mvina weights/rotor norm and vinardo_smina aromatic C / SA typing."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            receptor, ligand = directory / "receptor.pdbqt", directory / "ligand.pdbqt"
            receptor.write_text(_carbon(0, kind="A"), encoding="ascii")
            ligand.write_text("ROOT\n" + _carbon(4.5, kind="SA") + "ENDROOT\nTORSDOF 0\n",
                              encoding="ascii")
            box = ((2.5, 0, 0), (10, 10, 10))
            mvina = DockingSession(receptor, *box, scoring="mvina")
            d_mv = 4.5 - 1.9 - 2.0
            expected_mv = -0.049811 * exp(-4 * d_mv**2) - 0.007218 * exp(-0.25 * (d_mv - 3.0)**2)
            self.assertAlmostEqual(mvina.score_input(ligand), expected_mv, places=6)

            vs = DockingSession(receptor, *box, scoring="vinardo_smina")
            d_vs = 4.5 - 1.9 - 2.0  # aromatic A = 1.9, SA = 2.0, both hydrophobic
            expected_vs = -0.045 * exp(-1.5625 * d_vs**2) - 0.035 * (2.5 - d_vs) / 2.5
            self.assertAlmostEqual(vs.score_input(ligand), expected_vs, places=6)

    def test_lin_f9_long_range_sa_and_metal(self):
        """Check Lin_F9 8-12 A Gauss shell, SA acceptor, and Zn metal bond / radius."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            receptor, ligand = directory / "receptor.pdbqt", directory / "ligand.pdbqt"
            # 1. Long-range 8-12 A shell: only Gauss_61 and Gauss_62 are active at r = 9.5 A.
            receptor.write_text(_carbon(0, kind="C"), encoding="ascii")
            ligand.write_text("ROOT\n" + _carbon(9.5, kind="C") + "ENDROOT\nTORSDOF 0\n",
                              encoding="ascii")
            box = ((5.0, 0, 0), (12, 12, 12))
            sess = DockingSession(receptor, *box, scoring="lin_f9")
            d = 9.5 - 3.8
            expected_far = (-0.000896 * exp(-4 * (d - 2.5)**2)
                            - 0.006915 * exp(-4 * (d - 5.0)**2))
            self.assertAlmostEqual(sess.score_input(ligand), expected_far, places=6)

            # 2. Zn (radius 3.2, non-donor) + N (radius 1.8, polar) at r = 2.5 A (d = -2.5 A).
            rec_zn = directory / "rec_zn.pdbqt"
            lig_n = directory / "lig_n.pdbqt"
            rec_zn.write_text(_carbon(0, kind="Zn"), encoding="ascii")
            lig_n.write_text("ROOT\n" + _carbon(2.5, kind="N") + "ENDROOT\nTORSDOF 0\n",
                             encoding="ascii")
            sess_zn = DockingSession(rec_zn, (1.5, 0, 0), (10, 10, 10), scoring="lin_f9")
            d_zn = 2.5 - (3.2 + 1.8)
            expected_zn = (
                -0.032879 * exp(-4 * d_zn**2)
                - 0.000896 * exp(-4 * (d_zn - 2.5)**2)
                - 0.006915 * exp(-4 * (d_zn - 5.0)**2)
                + 0.244318 * d_zn**2
                - 3.356 * (-1.3 - d_zn) / 1.4
            )
            self.assertAlmostEqual(sess_zn.score_input(lig_n), expected_zn, places=5)

    def test_xbsh_directional_terms_and_split(self):
        """Check VinaXB, VinaSH, and VinaXBSH analytical energies and additivity."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            receptor, ligand = directory / "receptor.pdbqt", directory / "ligand.pdbqt"
            # Receptor OA acceptor at x = 3.2 A.
            receptor.write_text(_carbon(3.2, kind="OA"), encoding="ascii")
            # Ligand: C at x = -1.75, Cl at x = 0.0 (collinear C-Cl...OA, theta = 180 deg, r = 3.2 A).
            c_atom = f"ATOM      1  C   UNL     1      -1.750   0.000   0.000  1.00  0.00     0.000 C \n"
            cl_atom = f"ATOM      2  Cl  UNL     1       0.000   0.000   0.000  1.00  0.00     0.000 Cl\n"
            ligand.write_text(f"ROOT\n{c_atom}{cl_atom}ENDROOT\nTORSDOF 0\n", encoding="ascii")
            box = ((1.0, 0, 0), (10, 10, 10))
            e_vina = DockingSession(receptor, *box, scoring="vina").score_input(ligand)
            e_xb = DockingSession(receptor, *box, scoring="vina_xb").score_input(ligand)
            e_sh = DockingSession(receptor, *box, scoring="vinaSH").score_input(ligand)
            e_xbsh = DockingSession(receptor, *box, scoring="vina_xbsh").score_input(ligand)
            # Cl radius 1.8 + OA radius 1.7 = 3.5 -> d = -0.3 < good (-0.25) => D = 1, f(180) = 1.
            self.assertAlmostEqual(e_xb - e_vina, -0.265, places=5)
            self.assertAlmostEqual(e_sh - e_vina, 0.0, places=6)
            self.assertAlmostEqual(e_xbsh, e_xb, places=6)

            # Verify single vs batch docking parity on vina_xbsh.
            sess = DockingSession(receptor, *box, scoring="vina_xbsh")
            search = Search(starts=32, steps=3, rounds=0, finalists=8, refine_steps=3)
            r1 = sess.dock(ligand, seed=42, num_modes=1, search=search)
            r2 = sess.dock_many([ligand, ligand], seed=42, num_modes=1, search=search)
            self.assertAlmostEqual(r1.poses[0].affinity, r2[0].poses[0].affinity, places=6)

    def test_sulfur_contact(self):
        """The sulfur term is active only in the two sulfur-aware modes."""
        with TemporaryDirectory() as folder:
            receptor = Path(folder) / "receptor.pdbqt"
            ligand = Path(folder) / "sulfur.pdbqt"
            receptor.write_text(_carbon(3.2, kind="OA"), encoding="ascii")
            # A-S-A at the origin, with one aromatic C-S bond pointing at OA.
            rows = (_carbon(-1.75, kind="A"), _carbon(0, kind="S"), _carbon(0.3, 1.7, kind="A"))
            atoms = "".join(f"{row[:6]}{i:5d}{row[11:]}" for i, row in enumerate(rows, 1))
            ligand.write_text("ROOT\n" + atoms + "ENDROOT\nTORSDOF 0\n", encoding="ascii")
            try:
                cuda = devices("cuda")
            except RuntimeError:
                cuda = []
            for backend in (("opencl", "cuda") if cuda else ("opencl",)):
                def energy(name):
                    """Score the fixed input with a single specified function."""
                    return DockingSession(receptor, (1, 0, 0), (10, 10, 10),
                                          scoring=name, backend=backend).score_input(ligand)

                with self.subTest(backend=backend):
                    base = energy("vina")
                    self.assertAlmostEqual(energy("vina_xb"), base, places=5)
                    for scorer in ("vinaSH", "vina_xbsh"):
                        self.assertAlmostEqual(energy(scorer) - base, -0.32, places=5)

    def test_carbohydrate_scorers_non_glycan_and_cuda_parity(self):
        """Check vina_carb and glycotorch reduce to vina on non-glycans and match CUDA."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            receptor, ligand = directory / "receptor.pdbqt", directory / "ligand.pdbqt"
            receptor.write_text(_carbon(0, kind="C"), encoding="ascii")
            ligand.write_text("ROOT\n" + _carbon(4.5, kind="C") + "ENDROOT\nTORSDOF 0\n",
                              encoding="ascii")
            box = ((2.5, 0, 0), (10, 10, 10))
            base = DockingSession(receptor, *box, scoring="vina").score_input(ligand)
            for name in ("vina_carb", "glycotorch"):
                sess = DockingSession(receptor, *box, scoring=name)
                prep = sess.prepare_ligand(ligand)
                self.assertEqual(len(prep.chi.terms), 0)
                self.assertEqual(evaluate_chi(prep.coords, prep.chi), 0.0)
                self.assertAlmostEqual(sess.score_input(prep), base, places=6)
            try:
                cuda_devs = devices("cuda")
            except RuntimeError:
                cuda_devs = []
            if cuda_devs:
                for name in ("mvina", "vinardo_smina", "lin_f9", "vina_xb", "vinaSH",
                             "vina_xbsh", "vina_carb", "glycotorch"):
                    with self.subTest(cuda_scoring=name):
                        ocl = DockingSession(receptor, *box, scoring=name, backend="opencl").score_input(ligand)
                        cu = DockingSession(receptor, *box, scoring=name, backend="cuda").score_input(ligand)
                        self.assertAlmostEqual(ocl, cu, places=5)

    def test_linkage_energy_and_batch_offsets(self):
        """Check active CHI terms against the CPU and in the second ligand of a batch."""
        with TemporaryDirectory() as folder:
            receptor = Path(folder) / "receptor.pdbqt"
            receptor.write_text(_carbon(-4), encoding="ascii")
            ligand = Path(folder) / "glycan.pdbqt"
            ligand.write_text(_glycan(), encoding="ascii")
            plain = Path(folder) / "plain.pdbqt"
            plain.write_text("ROOT\n" + _carbon(0) + "ENDROOT\nTORSDOF 0\n", encoding="ascii")
            box = ((1, 0, 0), (14, 10, 10))
            search = Search(starts=32, steps=3, rounds=0, finalists=8, refine_steps=3)
            try:
                cuda = devices("cuda")
            except RuntimeError:
                cuda = []
            for backend in (("opencl", "cuda") if cuda else ("opencl",)):
                base = DockingSession(receptor, *box, backend=backend)

                def intra(session):
                    """Return raw intramolecular energy at the input conformation."""
                    item = session.prepare_ligand(ligand)
                    state = np.zeros((1, 7 + len(item.axes)), dtype=np.float32)
                    state[0, :3], state[0, 6] = item.pivot, 1
                    result = session._relax(state, item, session._ligand_buffers(item), 0, 0, exact=True)
                    return float(result.scores[0, 1])

                reference = intra(base)
                for name in ("vina_carb", "glycotorch"):
                    with self.subTest(backend=backend, scoring=name):
                        session = DockingSession(receptor, *box, scoring=name, backend=backend)
                        item = session.prepare_ligand(ligand)
                        chi = evaluate_chi(item.coords, item.chi)
                        self.assertAlmostEqual(intra(session) - reference, chi, delta=0.001)
                        one = session.dock(item, num_modes=1, search=search)
                        batch = session.dock_many([plain, item, item], num_modes=1, search=search)
                        for result in batch[1:]:
                            self.assertAlmostEqual(one.poses[0].affinity, result.poses[0].affinity, places=4)
