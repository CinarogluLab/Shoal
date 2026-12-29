"""CPU-only CLI checks for throughput search, full-directory indexing and recovery."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from shoal import _cuda_pipeline, _durable, _stream_cli, cli, ligand_index
from shoal.engine import Pose, Result
from shoal.structure import read_ligand


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/1iep"
COMMON = ["--backend", "cuda", "--warp-reduce", "--starts", "512", "--steps", "60",
          "--num-modes", "1", "--receptor", str(EXAMPLE / "receptor.pdbqt"),
          "--config", str(EXAMPLE / "box.txt")]


@pytest.fixture
def screen(tmp_path, monkeypatch):
    """Use real CPU parsing, checkpointing and CSV output with synthetic stream results."""
    directory, out = tmp_path / "input library", tmp_path / "results"
    directory.mkdir()
    ligand = (EXAMPLE / "ligand.pdbqt").read_bytes()
    for name in ("z.pdbqt", "a.pdbqt", "part.3.pdbqt", "x y.pdbqt", "ligand-\u03b2.pdbqt"):
        (directory / name).write_bytes(ligand)
    flags = [*COMMON, "--ligand-dir", str(directory), "--out-dir", str(out)]
    run = SimpleNamespace(directory=directory, out=out, flags=flags,
                          args=[*flags, "--throughput", "--streams", "3"],
                          sessions=[], calls=[], returned=[], fail_after=None, closed=0)

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected device access or conventional dispatch")

    def session(args, center, size, *, stream_contacts):
        run.sessions.append((args.workers, args.batch, args.streams, stream_contacts))
        return SimpleNamespace(prepare_maps=lambda: None, prepare_ligand=read_ligand,
                               _shape_for=lambda atoms, torsions: (atoms, torsions))

    def stream_jobs(session, groups, search, seed, batch, streams, **kwargs):
        """Reuse input coordinates, exercising the CLI without creating a CUDA lane."""
        run.calls.append((search, seed, batch, streams, kwargs))
        try:
            for group in groups:
                docked = []
                for parsed, source, _ in group:
                    run.returned.append(Path(source).name)
                    pose = Pose(parsed.coords, -7.125, -7.125, 0., 0., 0.)
                    docked.append(Result(parsed, [pose], {"total": 0., "maps": 0.}))
                yield group, docked
                if run.fail_after and len(run.returned) >= run.fail_after:
                    raise KeyboardInterrupt
        finally:
            run.closed += 1

    monkeypatch.setenv("SHOAL_INDEX_CACHE", str(tmp_path / "index"))
    monkeypatch.delenv("SHOAL_CUDA_POSES_PER_BLOCK", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(cli, "devices", forbidden)
    monkeypatch.setattr(cli, "DockingSession", forbidden)
    monkeypatch.setattr(cli, "_run_shard", forbidden)
    monkeypatch.setattr(cli, "_run_workers", forbidden)
    monkeypatch.setattr(cli, "_open_session", session)
    monkeypatch.setattr(_stream_cli, "host_available", lambda: True)
    monkeypatch.setattr(_stream_cli, "host_window", lambda jobs: [None] * len(jobs))
    monkeypatch.setattr(_stream_cli, "host_save_many", lambda block: [0] * len(block))
    monkeypatch.setattr(_durable, "_library", lambda: None)
    monkeypatch.setattr(_cuda_pipeline, "stream_jobs", stream_jobs)
    return run


def test_defaults_and_standard_stream_output(screen):
    """A standard 512/60 stream must retain the positional API and flat writer."""
    args = cli._parser().parse_args([])
    assert not args.throughput and not args.resume
    assert (args.backend, args.workers, args.batch, args.streams) == ("opencl", 7, 16, 0)
    assert (args.starts, args.steps, args.num_modes) == (2048, 60, 9)
    assert cli.main([*screen.flags, "--streams=1", "--quiet"]) == 0
    assert screen.calls[0][-1] == {}
    assert len(list(screen.out.glob("*_out.pdbqt"))) == 5
    assert not (screen.out / ".shoal").exists()


@pytest.mark.parametrize("bad", [
    ["--streams", "0"], ["--workers", "2"], ["--backend", "opencl"], ["--staged"],
    ["--auto-stage"], ["--no-shapes"], ["--no-sort-batches"], ["--share-receptor-maps"],
    ["--starts", "2048"], ["--starts", "256"], ["--steps", "120"], ["--num-modes", "2"],
    ["--rounds", "0"], ["--finalists", "32"], ["--refine-steps", "10"], ["--seed", "-1"],
    ["--batch", "65"], ["--batch", "1"], ["--scoring", "vinardo"], ["--flex", "side.pdbqt"],
    ["--vina-weights", "1", "2", "3", "4", "5"], ["--gnina-rescore"], ["--list-devices"],
    ["--ligand", "other.pdbqt"], ["--ligand-index", "inputs.txt"], ["--overwrite"],
    ["--summary", "other.csv"], ["--resume", "--overwrite"],
])
def test_incompatible_options_fail_before_startup(screen, bad, capsys):
    """Reject invalid schedules and layout overrides without starting either search."""
    assert cli.main([*screen.args, *bad]) == 1
    assert "--" in capsys.readouterr().err
    assert not screen.sessions and not screen.out.exists()


@pytest.mark.parametrize("omit", ["--streams", "--ligand-dir", "--out-dir", "--warp-reduce"])
def test_missing_required_flags(screen, omit, capsys):
    """The opt-in search cannot inherit a zero stream count or a default output directory."""
    args = screen.args.copy()
    pos = args.index(omit)
    del args[pos:pos + (1 if omit == "--warp-reduce" else 2)]
    assert cli.main(args) == 1
    assert omit in capsys.readouterr().err
    assert not screen.sessions and not screen.out.exists()


def test_opt_in_is_explicit(screen, capsys):
    """An abbreviated option must not silently change the search."""
    assert cli.main([*screen.flags, "--streams", "1", "--thro"]) == 1
    assert "--throughput" in capsys.readouterr().err
    assert not screen.sessions and not screen.out.exists()


def test_resume_guard_and_exclusive_destination(screen, capsys):
    """Never start over on an invalid resume, or adopt an existing output directory."""
    for flags in ([], ["--streams", "2"]):
        assert cli.main([*screen.flags, *flags, "--resume"]) == 1
        assert "--throughput" in capsys.readouterr().err
    assert cli.main([*screen.args, "--resume"]) == 1
    assert "checkpoint" in capsys.readouterr().err
    assert not screen.out.exists()
    screen.out.mkdir()
    assert cli.main(screen.args) == 1
    assert "fresh" in capsys.readouterr().err
    assert not screen.sessions and not list(screen.out.iterdir())


def test_full_directory_and_completed_resume(screen):
    """Refresh a stale index, keep CSV order, and repair files without a second session."""
    ligand_index.directory_ligands(screen.directory)
    new = screen.directory / "added.pdbqt"
    new.write_bytes((screen.directory / "a.pdbqt").read_bytes())
    expected = sorted(screen.directory.glob("*.pdbqt"))
    assert cli.main(screen.args) == 0
    assert screen.sessions == [(1, 64, 3, True)]
    search, seed, batch, streams, options = screen.calls[0]
    assert (seed, batch, streams, options) == (42, 64, 3, {"throughput": True})
    assert (search.starts, search.steps, search.staged) == (512, 60, False)
    assert (search.rounds, search.finalists, search.refine_steps) == (3, 48, 54)
    index = ligand_index._index_path(screen.directory)
    assert json.loads(index.read_bytes()) == [p.name for p in expected]
    summary = screen.out / "scores.csv"
    with summary.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [row["ligand"] for row in rows] == list(map(str, expected))
    assert all(row["status"] == "ok" and float(row["best_score"]) == -7.125 for row in rows)
    poses = [Path(row["pose_path"]) for row in rows]
    assert set(poses) == set(screen.out.rglob("*.pdbqt"))
    assert all(p.parent.name.startswith("part-") for p in poses)
    payload = poses[0].read_bytes()
    poses[0].unlink()
    assert cli.main([*screen.args, "--resume", "--quiet"]) == 0
    assert poses[0].read_bytes() == payload
    assert len(screen.sessions) == len(screen.calls) == 1


def test_interruption_and_partial_resume(screen):
    """Commit before exit, reject changed settings, and skip exactly the committed prefix."""
    args = [*screen.args, "--batch", "2"]
    screen.fail_after = 2
    assert cli.main(args) == 130
    assert screen.closed == 1 and len(screen.returned) == 2
    assert (screen.out / ".shoal/results.sqlite").is_file()
    assert not (screen.out / "scores.csv").exists()
    screen.fail_after = None
    assert cli.main([*args, "--resume", "--seed", "9"]) == 1
    assert len(screen.sessions) == 1
    assert cli.main([*args, "--resume"]) == 0
    assert screen.returned == [p.name for p in sorted(screen.directory.glob("*.pdbqt"))]
    assert len(screen.sessions) == screen.closed == 2


def test_resume_rechecks_directory_membership(screen, capsys):
    """An uncommitted rename must invalidate the run even with a cached index of equal size."""
    args = [*screen.args, "--batch", "2"]
    screen.fail_after = 2
    assert cli.main(args) == 130
    (screen.directory / "z.pdbqt").rename(screen.directory / "renamed.pdbqt")
    assert cli.main([*args, "--resume"]) == 1
    assert "checkpoint" in capsys.readouterr().err
    assert len(screen.sessions) == 1 and not (screen.out / "scores.csv").exists()


def test_bad_ligand_prevents_successful_summary(screen, capsys):
    """Do not publish a partial success when one ligand cannot be parsed."""
    (screen.directory / "broken.pdbqt").write_text("invalid")
    assert cli.main(screen.args) == 1
    assert "Could not prepare 1 ligand" in capsys.readouterr().err
    assert len(screen.returned) == 5
    assert not (screen.out / "scores.csv").exists()


def test_commit_failure_reaches_cli(screen, monkeypatch, capsys):
    """A failed asynchronous commit cannot publish a successful score report."""
    def fail(*args):
        raise RuntimeError("checkpoint failure")

    monkeypatch.setattr(_durable.Results, "save", fail)
    assert cli.main([*screen.args, "--batch", "2"]) == 1
    assert "checkpoint failure" in capsys.readouterr().err
    assert screen.closed == 1 and not (screen.out / "scores.csv").exists()


def test_throughput_pilot_uses_planned_subset(screen, monkeypatch, tmp_path):
    """Run the tuner's real temporary output path, comparing only streamed results."""
    from shoal import autotune

    gpu = SimpleNamespace(name="fake", driver_version="test")
    monkeypatch.setattr(autotune, "_device", lambda *args: gpu)
    report = tmp_path / "tuning.json"
    args = ["autotune", *COMMON, "--throughput", "--ligand-dir", str(screen.directory),
            "--sample-size", "4", "--stream-counts", "1", "2", "--batch-sizes", "2",
            "--report", str(report)]
    assert cli.main(args) == 0
    assert {call[3] for call in screen.calls} == {1, 2}
    assert all(call[-1] == {"throughput": True} for call in screen.calls)
    assert len(screen.returned) == 4 * len(screen.calls)
    assert json.loads(report.read_bytes())["search"]["throughput"] is True
    assert not screen.out.exists()


def test_throughput_requires_specialized_kernels(screen, monkeypatch, capsys):
    """A process-level kernel override must never bypass the checkpoint search."""
    monkeypatch.setenv("SHOAL_CUDA_POSES_PER_BLOCK", "2")
    for args in (screen.args, [*screen.args, "--resume"]):
        assert cli.main(args) == 1
        assert "SHOAL_CUDA_POSES_PER_BLOCK" in capsys.readouterr().err
        assert not screen.sessions
