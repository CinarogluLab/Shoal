"""Regression tests for the CUDA selection and final refinement paths. Skip only when CUDA hardware is unavailable."""

from pathlib import Path

import numpy as np
import pytest

from shoal import cli, engine

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "1iep"


@pytest.fixture(scope="module")
def session():
    """Use one CUDA context and the bundled prepared inputs for the tests."""
    pytest.importorskip("cuda.bindings")
    if not engine.devices("cuda"):
        pytest.skip("No CUDA device available")
    return engine.DockingSession(
        EXAMPLE / "receptor.pdbqt", *cli.read_box(EXAMPLE / "box.txt"),
        backend="cuda", warp_reduce=True,
    )


@pytest.mark.parametrize("starts", [512, 1024, 2048])
def test_ordered_pose_identity(session, starts):
    """Switch off only device selection, holding the independent random streams fixed."""
    ligands = [EXAMPLE / "ligand.pdbqt"] * 3
    settings = dict(seeds=[42, 101, 7], num_modes=3, search=engine.Search(starts=starts))
    assert session._resident
    optimized = session.dock_many(ligands, **settings)
    session._resident = False
    try:
        reference = session.dock_many(ligands, **settings)
    finally:
        session._resident = True
    for new, old in zip(optimized, reference, strict=True):
        for pose, expected in zip(new.poses, old.poses, strict=True):
            assert pose.coords.tobytes() == expected.coords.tobytes()
            assert pose.affinity == expected.affinity
            assert pose.intermolecular == expected.intermolecular
            assert pose.intramolecular == expected.intramolecular


@pytest.mark.parametrize("cutoff", [1.25, 1.6])
def test_late_distinct_poses(session, cutoff):
    """Force ranking ties and nearly coincident poses across several CUDA mask tiles."""
    n, atoms = 2048, 8
    xyz = np.zeros((n, atoms, 4), dtype=np.float32)
    xyz[1::3, :, 0] = cutoff
    xyz[-50:, :, 0] = 4 * np.arange(1, 51)[:, None]
    params = np.zeros((n, 7), dtype=np.float32)
    params[:, 0] = np.arange(n)
    scores = np.zeros((n, 2), dtype=np.float32)
    jobs = [[atoms, 0, n, 0, 0, 0, 0, 0, 0, 0]]
    heavy = [np.ones(atoms, dtype=bool)]
    upload = session._read_buffer
    data = (jobs, upload(np.asarray(jobs, dtype=np.int32)), upload(params), upload(scores),
            upload(xyz), [])
    candidates = [engine._Candidates(params, scores, data[4], atoms)]
    expected = session._parents(candidates, heavy, 48, cutoff)
    actual = session._parents(data, heavy, 48, cutoff)
    assert len(actual[0]) == 48
    np.testing.assert_array_equal(actual[0], expected[0])


def test_wide_final_pass(session, monkeypatch):
    """Cross the old 256-pose boundary and require identical poses under both caps."""
    assert session._final_launch_limit == 8192
    ligands = [EXAMPLE / "ligand.pdbqt"] * 16
    options = dict(seeds=list(range(16)), num_modes=3, max_jobs=16,
                   search=engine.Search(starts=512, steps=60, finalists=48))
    wide = session.dock_many(ligands, **options)
    monkeypatch.setattr(session, "_final_launch_limit", 256)
    narrow = session.dock_many(ligands, **options)
    assert len(wide) == len(narrow) == 16
    for new, old in zip(wide, narrow, strict=True):
        for pose, expected in zip(new.poses, old.poses, strict=True):
            assert pose.coords.tobytes() == expected.coords.tobytes()
            assert pose.affinity == expected.affinity
            assert pose.intermolecular == expected.intermolecular
            assert pose.intramolecular == expected.intramolecular


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("atoms", [16, 48, 64])
def test_pair_masks_match_full_kernel(session, tmp_path, monkeypatch, atoms, exact):
    """Exercise both half warps, 64-bit peer masks and unequal job lengths."""
    if atoms == 16:
        if not session._half_warp:
            pytest.skip("Needs independent half-warp synchronization")
        assert session._shape_for(17, 8) == (32, 8)
        assert session._shape_for(16, 9) == (48, 12)
    assert session._shape_for(atoms, 8)[0] == atoms
    # The last eight atoms form a nested chain. Mixed atom types exercise
    # pose-local contact ballots and the last atom sets the highest peer bit.
    lines = ["ROOT"]
    root = atoms - 8
    for i in range(1, atoms + 1):
        if i == root + 1:
            lines.append("ENDROOT")
        if i > root:
            lines.append(f"BRANCH {i-1} {i}")
        x, y, z = 1.2 * (i - root), 0.6 * (i % 2), 0.3 * (i % 3)
        kind = {root-7: "OA", root: "A", atoms-2: "N", atoms-1: "HD"}.get(i, "C")
        lines.append(f"ATOM  {i:5d}  C   UNL     1    {x:8.3f}{y:8.3f}{z:8.3f}"
                     f"  1.00  0.00     0.000 {kind}")
    lines.extend(f"ENDBRANCH {i-1} {i}" for i in range(atoms, root, -1))
    path = tmp_path / "chain.pdbqt"
    path.write_text("\n".join([*lines, "TORSDOF 8", ""]))
    ligand = session.prepare_ligand(path)
    assert any(atoms - 1 in peers for peers in ligand.peers)
    session.prepare_maps()
    rng = np.random.default_rng(101)
    starts = [session._initial_states(rng, n, ligand) for n in (19, 9)]
    ligands = [ligand, ligand]
    buffers = session._batch_buffers(ligands)

    def relax():
        """Run the same initial states with the current kernel shape."""
        return session._relax_many(starts, ligands, buffers, 12, 0.22, exact=exact)

    small = relax()
    monkeypatch.setattr(session, "_half_warp", False)
    # Also compare the half warp against its 32-lane specialization.
    for shapes in ((True, False) if atoms == 16 else (False,)):
        monkeypatch.setattr(session, "shapes", shapes)
        for actual, expected in zip(small, relax(), strict=True):
            assert actual.states.tobytes() == expected.states.tobytes()
            assert actual.scores.tobytes() == expected.scores.tobytes()
            assert session._coordinates(actual).tobytes() == session._coordinates(expected).tobytes()
