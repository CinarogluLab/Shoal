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
        "--worker-counts", "1", "2", "--batch-sizes", "32", "64", "--sample-size", "65",
        "--report", str(report),
    ]
    run = SimpleNamespace(args=args, report=report, calls=Counter(), samples=[], time=0,
                          fastest=(1, 64, 3), change=None, validated=False)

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
            assert key == (1, 8, 0) and len(jobs) == 8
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

    monkeypatch.setitem(sys.modules, "shoal._stream_cli", SimpleNamespace(check_host=check_host))
    monkeypatch.setattr(autotune, "_device", device)
    monkeypatch.setattr(autotune, "_dispatch", dispatch)
    monkeypatch.setattr(autotune, "perf_counter", lambda: run.time)
    return run


@pytest.mark.parametrize("winner", [(1, 16, 3), (1, 32, 2), (1, 64, 3), (2, 32, 0)])
def test_stream_sweep_keeps_controls_and_verifies_repeats(pilot, capsys, winner):
    """Use one full sample for all candidates, including both possible scheduling paths."""
    pilot.fastest = winner
    assert cli.main(pilot.args) == 0
    assert next(iter(pilot.calls)) == CONTROL
    streams = {(1, cap, n) for cap in (16, 32, 64) for n in range(1, 5)}
    assert set(pilot.calls) == {(1, 32, 0), (2, 32, 0), CONTROL} | streams
    assert pilot.calls[winner] == 3 and len(pilot.samples) == 19
    assert all(jobs == pilot.samples[0] and len(jobs) == 65 for jobs in pilot.samples)
    assert not pilot.samples[0][0][1].parent.exists()
    report = json.loads(pilot.report.read_bytes())
    workers, batch, streams = winner
    assert report["recommendation"] == {
        "workers": workers, "batch": batch, "streams": streams, "ligands_per_second": 65,
    }
    assert report["verification"]["reference"] == {"workers": 1, "batch": 64, "streams": 0}
    assert report["verification"]["poses_per_trial"] == 65
    assert report["verification"]["compared_trials"] == 18
    assert {(row["workers"], row["batch"], row["streams"]): len(row["wall_seconds"])
            for row in report["trials"]} == pilot.calls
    flags = (f"--workers {workers} --batch {batch} --streams {streams} --backend cuda --warp-reduce "
             "--starts 512 --steps 60 --num-modes 1")
    assert f"Recommended: {flags}" in capsys.readouterr().out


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
