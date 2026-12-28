"""Check stream selection, validation, and the opt-in end-to-end CUDA path."""

import csv
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from shoal import cli
from shoal import _stream_cli as runner


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "1iep"
BUDGETS = [(256, 60), (512, 60), (1024, 60), (2048, 60), (2048, 120)]
COMMON = ["--backend", "cuda", "--warp-reduce", "--starts", "512", "--steps", "60",
          "--num-modes", "1", "--receptor", str(EXAMPLE / "receptor.pdbqt"),
          "--config", str(EXAMPLE / "box.txt")]


@pytest.mark.parametrize("starts,steps", BUDGETS + [(128, 60), (256, 120), (1024, 120)])
def test_stream_budget_preflight(monkeypatch, starts, steps):
    """Check both entry points with no device, queue or driver calls."""
    from shoal._cuda_pipeline import _validate
    from shoal.engine import Search

    monkeypatch.setattr(runner, "host_available", lambda: True)
    monkeypatch.setattr("shoal._cuda_pipeline.supported_platform", lambda: True)
    args = cli._parser().parse_args([*COMMON, "--workers", "1", "--streams", "3",
                                    "--starts", str(starts), "--steps", str(steps)])
    session = SimpleNamespace(_resident=True, scoring="vina", _flex=None, _scoring_label=None,
                              _rank_on_gpu=True, batched_select=True, sort_batches=True,
                              _gpu_seconds=None, _build_options=["-DSHOAL_WARP_REDUCE"])
    search = Search(starts=starts, steps=steps)
    if (starts, steps) in BUDGETS:
        cli._stream_requirements(args)
        _validate(session, search, 0, 64, 3)
    else:
        with pytest.raises(ValueError, match="fixed refinement"):
            cli._stream_requirements(args)
        with pytest.raises(ValueError, match="search budget"):
            _validate(session, search, 0, 64, 3)


@pytest.mark.parametrize("starts", [256, 1024])
@pytest.mark.parametrize("torsions", [0, 32])
def test_pilot_draw_order(starts, torsions):
    """CPU only. Check all three rounds against the conventional RNG sequence."""
    from shoal._cuda_pipeline import _draw_table
    from shoal.engine import _mutate, _random_states

    center, size = np.zeros(3), np.full(3, 20.0)
    stream, control = np.random.default_rng(7), np.random.default_rng(7)
    for rng in (stream, control):
        states = _random_states(rng, starts, center, size, torsions)
    history = ()
    count = starts // 2
    fresh = count // 8
    for parents, radius, angle in [(48, 1.8, 0.65), (1, 0.9, 0.36), (23, 1.8, 0.65)]:
        history += (parents,)
        table = _draw_table(stream, starts, center, size, torsions, history)
        ids = control.choice(parents, size=count)
        _mutate(control, states[ids], radius, angle)
        tail = _random_states(control, fresh, center, size, torsions)
        assert table.shape == (count + fresh, 8 + torsions)
        np.testing.assert_array_equal(table[:count, 0], ids)
        np.testing.assert_array_equal(table[count:, 1:], tail)
        assert stream.bit_generator.state == control.bit_generator.state


def test_stream_defaults_are_local(monkeypatch):
    """Opting in uses a single process and never changes general scheduling defaults."""
    args = cli._parser().parse_args([])
    assert (args.workers, args.batch, args.streams) == (7, 16, 0)
    monkeypatch.setattr(runner, "host_available", lambda: True)
    seen = []

    def capture(options, *unused):
        """Record the effective schedule without touching a GPU."""
        seen.append((options.workers, options.batch, options.streams))
        return 0

    monkeypatch.setattr(runner, "screen", capture)
    assert cli.main([*COMMON, "--streams", "3"]) == 0
    assert cli.main([*COMMON, "--batch=8", "--streams", "1"]) == 0
    assert cli.main([*COMMON, "--streams=20"]) == 0
    assert seen == [(1, 64, 3), (1, 8, 1), (1, 64, 20)]
    with pytest.raises(SystemExit):
        cli.main([*COMMON, "--streams", "21"])


@pytest.mark.parametrize("invalid", [
    ["--workers", "2"], ["--staged"], ["--backend", "opencl"], ["--num-modes", "9"],
    ["--batch", "65"], ["--steps", "5"], ["--auto-stage"], ["--no-sort-batches"],
    ["--share-receptor-maps"], ["--flex", "sidechains.pdbqt"],
])
def test_stream_rejections(invalid, tmp_path):
    """Reject incompatible jobs without creating any outputs or opening CUDA."""
    out = tmp_path / "absent"
    assert cli.main([*COMMON, "--streams", "3", "--out-dir", str(out), *invalid]) == 1
    assert not out.exists()


@pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="Native stream platforms only")
@pytest.mark.parametrize("starts,steps", BUDGETS)
def test_stream_outputs_match_reference(tmp_path, starts, steps):
    """Cross a batch and stream boundary, including the final short batch."""
    pytest.importorskip("cuda.bindings")
    if not runner.host_available() or not cli.devices("cuda"):
        pytest.skip("Needs the optional native host library and a CUDA GPU")
    ligands = tmp_path / "ligands"
    ligands.mkdir()
    for i in range(81):
        shutil.copyfile(EXAMPLE / "ligand.pdbqt", ligands / f"lig{i}.pdbqt")
    scores = []
    files = []
    # Reuse the same destination names so complete CSV bytes are comparable.
    folder = tmp_path / "out"
    for streams in (0, 1, 3, 8, 20):
        assert cli.main([*COMMON, "--ligand-dir", str(ligands), "--out-dir", str(folder),
                         "--workers", "1", "--batch", "4", "--streams", str(streams),
                         "--starts", str(starts), "--steps", str(steps)]) == 0
        with (folder / "scores.csv").open(encoding="utf8", newline="") as stream:
            entries = list(csv.DictReader(stream))
        assert len(entries) == 81 and all(x["status"] == "ok" for x in entries)
        scores.append((folder / "scores.csv").read_bytes())
        files.append({p.name: p.read_bytes() for p in folder.glob("*.pdbqt")})
        folder.rename(tmp_path / f"out{streams}")
    assert len(files[0]) == 81 and all(group == files[0] for group in files[1:])
    assert all(csv_bytes == scores[0] for csv_bytes in scores[1:])


def test_stream_groups_keep_short_tails_in_their_shape():
    """A larger ligand must not widen the last short batch of smaller ones."""
    sizes = [40, 14, 16, 30, 16, 14, 15, 48]
    ligands = [SimpleNamespace(coords=range(n), axes=()) for n in sizes]
    session = SimpleNamespace(prepare_ligand=lambda item: item,
                              _shape_for=lambda n, t: ((n + 15) // 16 * 16, 8))
    jobs = [(i, i) for i in range(len(sizes))]
    first = SimpleNamespace(result=lambda: ligands)
    groups = runner._groups(session, jobs, None, first, {}, 3)
    assert [[i for _, i, _ in group] for group in groups] == [[1, 2, 4], [5, 6], [3], [0, 7]]
