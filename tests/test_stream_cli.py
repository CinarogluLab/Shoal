"""Check stream selection, validation, and the opt-in end-to-end CUDA path."""

import csv
from pathlib import Path
import shutil
import sys

import pytest

from shoal import cli
from shoal import _stream_cli as runner


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "1iep"
COMMON = ["--backend", "cuda", "--warp-reduce", "--starts", "512", "--steps", "60",
          "--num-modes", "1", "--receptor", str(EXAMPLE / "receptor.pdbqt"),
          "--config", str(EXAMPLE / "box.txt")]


def test_stream_defaults_are_local(monkeypatch):
    """Opting in uses a single process and never changes general scheduling defaults."""
    args = cli._parser().parse_args([])
    assert (args.workers, args.batch, args.streams) == (7, 16, 0)
    monkeypatch.setattr(runner, "host_available", lambda: True)
    monkeypatch.setattr(runner.sys, "platform", "win32")
    seen = []

    def capture(options, *unused):
        """Record the effective schedule without touching a GPU."""
        seen.append((options.workers, options.batch, options.streams))
        return 0

    monkeypatch.setattr(runner, "screen", capture)
    assert cli.main([*COMMON, "--streams", "3"]) == 0
    assert cli.main([*COMMON, "--batch=8", "--streams", "1"]) == 0
    assert seen == [(1, 64, 3), (1, 8, 1)]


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


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native path")
@pytest.mark.parametrize("starts,steps", [(512, 60), (2048, 60), (2048, 120)])
def test_stream_outputs_match_reference(tmp_path, starts, steps):
    """Cross a batch and stream boundary, including the final short batch."""
    pytest.importorskip("cuda.bindings")
    if not runner.host_available() or not cli.devices("cuda"):
        pytest.skip("Needs the optional Windows host library and a CUDA GPU")
    ligands = tmp_path / "ligands"
    ligands.mkdir()
    for i in range(17):
        shutil.copyfile(EXAMPLE / "ligand.pdbqt", ligands / f"lig{i}.pdbqt")
    scores = []
    files = []
    for streams in (0, 1, 3):
        folder = tmp_path / f"out{streams}"
        assert cli.main([*COMMON, "--ligand-dir", str(ligands), "--out-dir", str(folder),
                         "--workers", "1", "--batch", "4", "--streams", str(streams),
                         "--starts", str(starts), "--steps", str(steps)]) == 0
        with (folder / "scores.csv").open(encoding="utf8", newline="") as stream:
            entries = list(csv.DictReader(stream))
        assert len(entries) == 17 and all(x["status"] == "ok" for x in entries)
        scores.append([(r["ligand"], r["best_score"]) for r in entries])
        files.append({p.name: p.read_bytes() for p in folder.glob("*.pdbqt")})
    assert len(files[0]) == 17 and files[0] == files[1] == files[2]
    assert scores[0] == scores[1] == scores[2]
