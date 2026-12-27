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
