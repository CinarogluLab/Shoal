"""Exercise stage-in, transfer, checkpoint integrity and both levels of recovery."""

import csv
import io
from pathlib import Path
import zipfile

import pytest

from shoal import _cuda_host, _scratch, cli
from test_throughput_cli import screen  # noqa: F401  (shared CPU-only CUDA fixture)


def _args(screen, tmp_path, n=2):
    """Use several chunks even with the five-ligand fixture."""
    return [*screen.args, "--local-scratch", str(tmp_path / "scratch"),
            "--scratch-chunk-size", str(n)]


def _zip_args(screen, tmp_path, members):
    """Use an archive instead of the original ligand directory."""
    path = tmp_path / "library.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members:
            z.writestr(name, data)
    args = _args(screen, tmp_path)
    i = args.index("--ligand-dir")
    args[i:i+2] = ["--ligand-archive", str(path)]
    return args


def _results(out):
    """Read the public CSV in ligand order and dereference each documented path."""
    with (out / "scores.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    result = []
    for row in rows:
        path = row["pose_path"]
        if "!/" in path:
            archive, member = path.rsplit("!/", 1)
            with zipfile.ZipFile(archive) as z:
                assert row in list(csv.DictReader(io.StringIO(z.read("scores.csv").decode())))
                pose = z.read(member)
        else:
            pose = Path(path).read_bytes()
        assert row["status"] == "ok" and pose
        result.append((Path(row["ligand"]).name, row["best_score"], pose))
    return result


@pytest.mark.parametrize("archive", [False, True])
def test_output_matches_direct_and_resume_skips_gpu(screen, tmp_path, archive, monkeypatch):
    """Compare pose bytes, order and scores, including Unicode and parser fallback."""
    monkeypatch.setattr(_cuda_host, "_library", lambda: None)
    direct = tmp_path / "direct"
    assert cli.main([*screen.args, "--out-dir", str(direct)]) == 0
    args = _args(screen, tmp_path)
    if archive:
        members = [(p.name, p.read_bytes()) for p in sorted(screen.directory.iterdir(), reverse=True)]
        args = _zip_args(screen, tmp_path, members)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "mine").write_bytes(b"keep")
    assert cli.main(args) == 0
    assert len(screen.sessions) == 2  # One session per invocation across all chunks.
    assert len(list(screen.out.glob("*.zip"))) == 3
    assert not list(screen.out.rglob("*.pdbqt"))
    assert _results(screen.out) == _results(direct)
    assert cli.main([*args, "--resume"]) == 0
    assert len(screen.sessions) == 2
    assert list(scratch.iterdir()) == [scratch / "mine"]
    assert (scratch / "mine").read_bytes() == b"keep"
    assert cli.main(args) == 1
    assert cli.main([*args, "--resume", "--seed", "184"]) == 1
    assert cli.main([*args, "--resume", "--scratch-chunk-size", "3"]) == 1


def test_same_node_batch_recovery(screen, tmp_path):
    """Keep an unfinished chunk's committed rows and check their inputs before reuse."""
    args = [*_args(screen, tmp_path, 5), "--batch", "2"]
    screen.fail_after = 2
    assert cli.main(args) == 130
    assert not (screen.out / "scores.csv").exists()
    assert len(screen.returned) == 2
    saved = screen.directory / screen.returned[0]
    original = saved.read_bytes()
    saved.write_bytes(original + b"\n")
    screen.fail_after = None
    assert cli.main([*args, "--resume"]) == 1
    saved.write_bytes(original)
    assert cli.main([*args, "--resume"]) == 0
    assert len(set(screen.returned)) == len(screen.returned) == len(_results(screen.out)) == 5


def test_resume_on_another_node(screen, tmp_path):
    """Only chunks missing from durable storage must be rerun on a new node."""
    args = _args(screen, tmp_path)
    screen.fail_after = 4
    assert cli.main(args) == 130
    assert len(list(screen.out.glob("*.zip"))) == 1
    assert not (screen.out / "scores.csv").exists()
    done = set(screen.returned[:2])
    screen.returned.clear()
    screen.fail_after = None
    assert cli.main([*args, "--resume", "--local-scratch", str(tmp_path / "new")]) == 0
    assert len(screen.returned) == 3 and done.isdisjoint(screen.returned)
    assert len(_results(screen.out)) == 5


def test_bad_transfer_never_publishes(screen, tmp_path, monkeypatch):
    """A failed verification leaves the checkpoint available for retry."""
    args = _args(screen, tmp_path, 10)
    with monkeypatch.context() as mp:
        mp.setattr(_scratch.shutil, "copyfileobj", lambda src, dst, size: dst.write(b"partial"))
        assert cli.main(args) == 1
    assert not (screen.out / "scores.csv").exists() and not list(screen.out.glob("*.zip"))
    assert list((tmp_path / "scratch").rglob("results.sqlite"))
    screen.returned.clear()
    assert cli.main([*args, "--resume"]) == 0
    assert not screen.returned and len(_results(screen.out)) == 5


def test_verify_completed_archive_and_sources(screen, tmp_path):
    """Do not silently replace corrupted archives or skip changed inputs."""
    args = _args(screen, tmp_path)
    assert cli.main(args) == 0
    source = min(screen.directory.iterdir())
    original = source.read_bytes()
    source.write_bytes(original + b"\n")
    assert cli.main([*args, "--resume"]) == 1
    source.write_bytes(original)
    archive = min(screen.out.glob("*.zip"))
    archive.write_bytes(b"corrupt")
    assert cli.main([*args, "--resume"]) == 1
    assert archive.read_bytes() == b"corrupt"


@pytest.mark.parametrize("bad", ["../a.pdbqt", "/a.pdbqt", r"..\a.pdbqt", "x/a.pdbqt",
                                 "x:alt.pdbqt", ".pdbqt", "different.txt", "aux.pdbqt"])
def test_unsafe_input_member(screen, tmp_path, bad):
    """Reject archive traversal, platform aliases and nonligands before allocating."""
    args = _zip_args(screen, tmp_path, [(bad, b"test")])
    assert cli.main(args) == 1
    assert not screen.sessions and not screen.out.exists()


def test_link_and_duplicate_members(screen, tmp_path):
    """Reject ambiguous names, symbolic links and oversized members."""
    link = zipfile.ZipInfo("link.pdbqt")
    link.external_attr = 0o120777 << 16
    assert cli.main(_zip_args(screen, tmp_path, [(link, b"target")])) == 1
    with pytest.warns(UserWarning):
        args = _zip_args(screen, tmp_path, [("a.pdbqt", b"x"), ("a.pdbqt", b"y")])
    assert cli.main(args) == 1
    assert cli.main(_zip_args(screen, tmp_path, [("a.pdbqt", b"x" * 1048577)])) == 1
    assert not screen.out.exists()


def test_scratch_validation_and_automatic_mode(screen, tmp_path):
    """No silent switch to standard search or ambiguous input/output paths."""
    flags = [*screen.flags, "--local-scratch", str(tmp_path / "scratch")]
    for extra in (["--standard"], ["--num-modes", "2"], ["--scratch-chunk-size", "0"],
                  ["--ligand-archive", "test.zip"], ["--local-scratch", str(screen.out)]):
        assert cli.main([*flags, *extra]) == 1
    assert cli.main([*screen.flags, "--scratch-chunk-size", "5"]) == 1
    assert cli.main([*screen.flags, "--ligand-archive", "test.zip"]) == 1
    assert not screen.sessions and not screen.out.exists()
    assert cli.main(flags) == 0
    assert len(list(screen.out.glob("*.zip"))) == 1
    assert not (screen.out / ".shoal" / "results.sqlite").exists()


def test_native_byte_window_matches_file_reader(screen):
    """The optional C++ path must interpret the same bytes as a file-based window."""
    if not hasattr(_cuda_host._library(), "parse_window"):
        pytest.skip("Build the optional native helper to check the packed reader")
    path = min(screen.directory.iterdir())
    data = path.read_bytes()
    direct = _cuda_host.host_window([(path, None)])[0]
    staged, too_big, non_ascii = _cuda_host.parse_buffers([data, b"x" * 8192, b"\xff" + data])
    assert too_big is None and non_ascii is None
    assert direct is not None and staged is not None
    assert staged._raw == direct._raw == data
    for attr in ("coords", "pivot", "axes", "types", "affected"):
        assert getattr(staged, attr).tobytes() == getattr(direct, attr).tobytes()


def test_repacked_pose_mismatch_fails(screen, tmp_path):
    """A plausible replacement with a valid ZIP CRC must still match the journal."""
    args = _args(screen, tmp_path)
    assert cli.main(args) == 0
    archive = min(screen.out.glob("*.zip"))
    with zipfile.ZipFile(archive) as z:
        entries = [(name, z.read(name)) for name in z.namelist()]
    with zipfile.ZipFile(archive, "w") as z:
        for name, payload in entries:
            z.writestr(name, payload + b" " if name.startswith("poses/") else payload)
    assert cli.main([*args, "--resume"]) == 1


def test_lock_and_output_isolation(screen, tmp_path):
    """Two workers cannot publish to one run or write ordinary results into it."""
    args = _args(screen, tmp_path)
    assert cli.main(args) == 0
    with _scratch._locked(screen.out / ".shoal" / "lock"):
        assert cli.main([*args, "--resume"]) == 1
    assert cli.main([*screen.flags, "--standard", "--out-dir", str(screen.out / "nested")]) == 1
    assert not (screen.out / "nested").exists()


def test_scratch_rejects_opencl_queues(screen, tmp_path, capsys):
    """Reject the CUDA-only staging path before creating outputs or opening a device."""
    assert cli.main([*_args(screen, tmp_path), "--backend", "opencl"]) == 1
    assert "--local-scratch requires" in capsys.readouterr().err
    assert not screen.sessions and not screen.out.exists()
    assert not (tmp_path / "scratch").exists()
