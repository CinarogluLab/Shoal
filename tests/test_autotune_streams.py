"""CPU-only scheduling and byte-equivalence tests for the CUDA stream pilot."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from shoal import autotune, cli


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "1iep"
CONTROL = (1, 64, 0)


@pytest.mark.parametrize("error", [5, 32])
def test_windows_control_directory_lock(monkeypatch, error):
    """Retry a transient Windows lock without repeating the timed docking trial."""
    from unittest.mock import Mock

    folder = Mock()
    locked = PermissionError()
    locked.winerror = error
    folder.rename.side_effect = [locked, None]
    monkeypatch.setattr(autotune, "sleep", lambda _: None)
    autotune._save_control(folder, "reference")
    assert folder.rename.call_count == 2


@pytest.mark.parametrize("error, attempts", [(5, 6), (32, 6), (None, 1)])
def test_control_directory_failure_stops_tuning(monkeypatch, error, attempts):
    """Propagate a lasting lock or unrelated permission failure to the caller."""
    from unittest.mock import Mock

    folder = Mock()
    failure = PermissionError()
    failure.winerror = error
    folder.rename.side_effect = failure
    monkeypatch.setattr(autotune, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        autotune._save_control(folder, "reference")
    assert folder.rename.call_count == attempts


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    """Simulate the production dispatch contract, including a short tail and exact CSV paths."""
    ligands = tmp_path / "ligands"
    ligands.mkdir()
    for index in range(67):
        (ligands / f"{index}.pdbqt").touch()
    report = tmp_path / "pilot.json"
    args = [
        "autotune", "--tune-streams", "--backend", "cuda", "--warp-reduce",
        "--receptor", str(EXAMPLE / "receptor.pdbqt"), "--config", str(EXAMPLE / "box.txt"),
        "--ligand-dir", str(ligands), "--starts", "512", "--num-modes", "1",
        "--worker-counts", "1", "2", "--batch-sizes", "8", "32", "64", "--sample-size", "65",
        "--report", str(report),
    ]
    run = SimpleNamespace(args=args, report=report, calls=Counter(), samples=[], time=0,
                          fastest=(1, 8, 8), change=None, validated=False)

    def check_host():
        """Allow the real CLI settings validator to run on every test platform."""
        run.validated = True

    def device(*_):
        """Check that preflight precedes GPU discovery."""
        assert run.validated
        return SimpleNamespace(name="test GPU", driver_version="1")

    def dispatch(options, center, size, shards, search, modes, gnina, summary):
        """Write fresh outputs for every trial and change only the requested bytes."""
        assert options.backend == "cuda" and options.warp_reduce and options.quiet
        assert search.starts == 512 and modes == 1 and gnina is None
        assert len(shards) == options.workers
        key = (options.workers, options.batch, options.streams)
        jobs = [job for shard in shards for job in shard]
        run.time += 1 if key == run.fastest else 2
        if summary is None:
            assert key in ((1, 8, 0), (1, 8, 1)) and len(jobs) == 8
            for _, pose in jobs:
                pose.touch()
            return 0
        run.calls[key] += 1
        run.samples.append(jobs)
        if run.change == "failed" and options.streams:
            return 1
        with summary.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(cli._SCORE_COLUMNS)
            for ligand, pose in jobs:
                with pose.open("xb") as output:
                    output.write(b"pose\r\n")
                writer.writerow((ligand, "-7.123456789", pose, "ok", "", ""))
        last = jobs[-1][1]
        if key == run.fastest and run.calls[key] == 2:
            if run.change == "score":
                summary.write_bytes(summary.read_bytes().replace(b"6789", b"6788"))
            elif run.change == "pose":
                last.write_bytes(b"pose\n")
            elif run.change == "missing":
                last.unlink()
        if key == CONTROL and run.change == "bad_control":
            summary.write_bytes(summary.read_bytes().replace(b"ok", b"worker_error"))
        return 0

    monkeypatch.setattr("shoal._cuda_pipeline.supported_platform", lambda: True)
    monkeypatch.setitem(sys.modules, "shoal._stream_cli", SimpleNamespace(check_host=check_host))
    monkeypatch.setattr(autotune, "_device", device)
    monkeypatch.setattr(autotune, "_dispatch", dispatch)
    monkeypatch.setattr(autotune, "perf_counter", lambda: run.time)
    return run


@pytest.mark.parametrize("winner", [(1, 8, 8), (1, 32, 2), (1, 64, 1), (2, 32, 0)])
def test_stream_sweep_keeps_controls_and_verifies_repeats(pilot, capsys, winner):
    """Use one full sample for all candidates, including both possible scheduling paths."""
    pilot.fastest = winner
    assert cli.main(pilot.args) == 0
    assert next(iter(pilot.calls)) == CONTROL
    streams = {(1, cap, n) for cap in (8, 32, 64) for n in range(1, 21) if cap * n <= 65}
    assert set(pilot.calls) == {(1, 8, 0), (2, 8, 0), (1, 32, 0), (2, 32, 0), CONTROL} | streams
    assert pilot.calls[winner] == 3 and len(pilot.samples) == 20
    assert all(jobs == pilot.samples[0] and len(jobs) == 65 for jobs in pilot.samples)
    assert not pilot.samples[0][0][1].parent.exists()
    report = json.loads(pilot.report.read_bytes())
    workers, batch, streams = winner
    assert report["recommendation"] == {
        "workers": workers, "batch": batch, "streams": streams, "ligands_per_second": 65,
    }
    assert report["verification"]["reference"] == {"workers": 1, "batch": 64, "streams": 0}
    assert report["verification"]["poses_per_trial"] == 65
    assert report["verification"]["compared_trials"] == 19
    assert {(row["workers"], row["batch"], row["streams"]): len(row["wall_seconds"])
            for row in report["trials"]} == pilot.calls
    flags = (f"--workers {workers} --batch {batch} --streams {streams} --backend cuda --warp-reduce "
             "--starts 512 --steps 60 --num-modes 1")
    assert f"Recommended: {flags} --standard" in capsys.readouterr().out
    assert report["search"]["throughput"] is False


@pytest.mark.parametrize(("change", "message"), [
    ("score", "Score CSV differs"), ("pose", "Pose for"), ("missing", "missing score CSV or pose"),
    ("bad_control", "Incomplete control"), ("failed", "All CUDA stream trials failed"),
])
def test_stream_sweep_fails_closed(pilot, capsys, change, message):
    """Never recommend a schedule when the reference or a confirmation differs."""
    pilot.change = change
    assert cli.main(pilot.args) == 1
    log = capsys.readouterr()
    assert message in log.err and "Recommended:" not in log.out
    assert not pilot.report.exists()


@pytest.mark.parametrize(("extra", "message"), [
    (["--backend", "opencl"], "--backend cuda"), (["--staged"], "fixed refinement"),
    (["--num-modes", "2"], "--num-modes 1"), (["--starts", "128"], "fixed refinement"),
    (["--sample-size", "63"], "at least 64"),
])
def test_stream_preflight_error_precedes_dispatch(pilot, extra, message, capsys):
    """Surface the same eligibility error as production docking without running a pilot."""
    assert cli.main([*pilot.args, *extra]) == 1
    assert message in capsys.readouterr().err
    assert not pilot.samples and not pilot.report.exists()


def test_standard_cuda_pilot_uses_one_process(pilot):
    """Keep automatic stream tuning and the conventional control with --standard."""
    args = pilot.args.copy()
    args.remove("--tune-streams")
    del args[args.index("--worker-counts"):args.index("--sample-size")]
    pilot.fastest = (1, 16, 4)
    assert cli.main([*args, "--standard"]) == 0
    assert set(pilot.calls) == {CONTROL} | {
        (1, cap, n) for cap in (16, 32, 64) for n in range(1, 21) if cap * n <= 65
    }
    assert pilot.calls[pilot.fastest] == 3
    assert json.loads(pilot.report.read_bytes())["recommendation"]["streams"] == 4


def test_full_grid_and_custom_streams():
    """Measure each depth at each cap once, unless the user narrows the grid."""
    parser = cli._parser(tuning=True)
    args = parser.parse_args(["--tune-streams"])
    grid = autotune._candidates(args, 2048)
    assert len(grid) == 60
    assert set(grid) == {(1, cap, n) for cap in (16, 32, 64) for n in range(1, 21)}
    args = parser.parse_args(["--tune-streams", "--stream-counts", "20", "6", "20",
                              "--batch-sizes", "32"])
    assert autotune._candidates(args, 640) == [(1, 32, 6), (1, 32, 20)]
    with pytest.raises(ValueError, match="fill every stream"):
        autotune._candidates(args, 128)


@pytest.mark.parametrize("reason", ["disabled", "missing", "workers"])
def test_standard_worker_recommendation_pins_search(pilot, monkeypatch, capsys, reason):
    args = [flag for flag in pilot.args if flag not in ("--tune-streams", "--warp-reduce")]
    del args[args.index("--worker-counts"):args.index("--batch-sizes")]
    if reason == "disabled":
        args.append("--no-tune-streams")
    elif reason == "workers":
        args.extend(["--worker-counts", "1"])
    else:
        def missing():
            raise ValueError("Missing native library")

        monkeypatch.setattr(sys.modules["shoal._stream_cli"], "check_host", missing)

    def trial(options, *a, **kwargs):
        assert not options.throughput and not options.warp_reduce and not options.tune_streams
        return 1

    monkeypatch.setattr(autotune, "_device", lambda *a: SimpleNamespace(name="test", driver_version="1"))
    monkeypatch.setattr(autotune, "_trial", trial)
    assert cli.main(args) == 0
    assert "Recommended: --workers 1 --batch 8 --standard" in capsys.readouterr().out
    assert json.loads(pilot.report.read_bytes())["search"]["throughput"] is False


def test_optional_host_and_explicit_selection(pilot, monkeypatch, capsys):
    """Only an implicit stream request may fall back if the host library is missing."""
    def missing_host():
        """Simulate a source checkout without the optional host build."""
        raise ValueError("Missing native library")

    monkeypatch.setattr(sys.modules["shoal._stream_cli"], "check_host", missing_host)
    parser = cli._parser(tuning=True)
    base = ["--backend", "cuda", "--warp-reduce", "--num-modes", "1"]
    assert not autotune._use_streams(parser.parse_args(base), 1024)
    assert "Missing native library" in capsys.readouterr().out
    assert not autotune._use_streams(parser.parse_args([*base, "--no-tune-streams"]), 1024)
    for explicit in (["--tune-streams"], ["--stream-counts", "8"]):
        with pytest.raises(ValueError, match="Missing native library"):
            autotune._use_streams(parser.parse_args([*base, *explicit]), 1024)
    with pytest.raises(ValueError, match="conflicts"):
        autotune._use_streams(parser.parse_args([*base, "--stream-counts", "8", "--no-tune-streams"]), 1024)
