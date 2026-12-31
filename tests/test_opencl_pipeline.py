"""Compare resident OpenCL searches to explicit, host-driven search rounds."""
from pathlib import Path

import numpy as np
import pytest

from shoal import cli, engine, structure
from shoal._opencl_pipeline import _draw_cache, _mutated, stream_jobs

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _offspring(rng, selected, starts, round_id, fast):
    if fast:
        radius, angle = [(2., .75), (1.4, .5), (1., .4)][round_id]
        idx = rng.choice(len(selected), size=(6, starts // 4)).min(axis=0)
    else:
        radius, angle = (1.8, .65) if round_id != 1 else (.9, .36)
        idx = rng.choice(len(selected), size=starts // 2)
    child = selected[idx].copy()
    engine._mutate(rng, child, radius, angle)
    return child


@pytest.mark.parametrize("torsions", [0, 7, 12, 32])
@pytest.mark.parametrize("fast", [False, True])
def test_portable_mutations(torsions, fast):
    from types import SimpleNamespace

    session = SimpleNamespace(center=np.zeros(3), size=np.full(3, 20))
    rng = np.random.default_rng(82)
    search = engine.Search(starts=512)
    draw = _draw_cache(session, search, 82, fast)
    history = ()
    engine._random_states(rng, 512, session.center, session.size, torsions)
    for i, count in enumerate([48, 25, 41]):
        parents = np.random.default_rng(count).normal(size=(count, 7 + torsions)).astype(np.float32)
        child = _offspring(rng, parents, 512, i, fast)
        fresh = engine._random_states(rng, 32, session.center, session.size, torsions)
        expected = np.concatenate((parents, child, fresh))
        history += (count,)
        draw.cache_clear()
        actual = _mutated(parents, draw(torsions, history)[0], len(child))
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.fixture(scope="module")
def session():
    pytest.importorskip("pyopencl")
    try:
        devices = engine.devices("opencl")
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if not devices or engine._device(None).max_work_group_size < 256:
        pytest.skip("Requires an OpenCL GPU with 256-lane workgroups")
    ref = EXAMPLES / "1iep"
    return engine.DockingSession(ref / "receptor.pdbqt", *cli.read_box(ref / "box.txt"))


def _reference(session, ligand, search, seed, fast):
    """Use normal selection and NumPy mutation, including the six-way tournament."""
    if not fast:
        return session.dock_many([ligand], search=search, num_modes=1, seed=seed)[0].poses[0]
    ref = session.fork_queue()
    ref._programs = {}
    ref._build_options = [*ref._build_options, "-DSHOAL_CL_THROUGHPUT"]
    rng = np.random.default_rng(seed)
    buffers = ref._batch_buffers([ligand])
    heavy = ref._heavy_atoms(ligand)
    states = ref._initial_states(rng, search.starts, ligand)
    for i, rate in enumerate([.38, .28, .22, .22]):
        batch = ref._relax_many([states], [ligand], buffers, search.steps, rate)
        parents = ref._parents(batch, [heavy], 48, 1.6 if i < 3 else 1.25)[0]
        if i < 3:
            child = _offspring(rng, parents, search.starts, i, True)
            fresh = ref._initial_states(rng, search.starts // 16, ligand)
            states = np.concatenate((parents, child, fresh))
    batch = ref._relax_many([parents], [ligand], buffers, 54, .13, exact=True)
    return ref._poses(batch[0], ligand, heavy, 1)[0]


@pytest.mark.parametrize("fast", [False, True])
def test_streamed_search(session, fast):
    search = engine.Search(starts=512)
    ligands = [structure.read_ligand(EXAMPLES / p) for p in ("1iep/ligand.pdbqt", "p69.pdbqt")]
    reference = [_reference(session, ligand, search, 42, fast) for ligand in ligands]
    groups = [[(ligands[i], str(i), None) for _ in range(n)] for i, n in [(0, 2), (1, 3), (0, 1)]]
    results = list(stream_jobs(session, groups, search, 42, 3, 2, throughput=fast))
    assert len(results) == len(groups)
    for expected_group, (group, rows) in zip(groups, results, strict=True):
        assert group is expected_group
        for (_, index, _), row in zip(group, rows, strict=True):
            expected, got = reference[int(index)], row.poses[0]
            assert (expected.affinity, expected.intermolecular, expected.intramolecular) == (
                got.affinity, got.intermolecular, got.intramolecular)
            np.testing.assert_array_equal(expected.coords.view(np.uint32), got.coords.view(np.uint32))
    assert "-DSHOAL_CL_THROUGHPUT" not in session._build_options
