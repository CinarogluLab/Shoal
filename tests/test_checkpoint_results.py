"""CPU-only checkpoint tests with prepared ligands and synthetic top poses."""

from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes as ct
import hashlib
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

from shoal import _durable, _groupstore, cli
from shoal.engine import Pose, Result, Search
from shoal.structure import read_ligand


def _input(index, count=1):
    """Include a BOM and non-ASCII remark that the native parser delegates."""
    atoms = [
        f"HETATM{i:5d}  C   UNL     1    {i * 1.5:8.3f}   0.000   0.000"
        "  1.00  0.00     0.000 C\n"
        for i in range(1, count + 1)
    ]
    return (f"REMARK ligand {index} \u03b1\nROOT\n" + "".join(atoms)
            + "ENDROOT\nTORSDOF 0\n").encode("utf-8-sig")


@pytest.fixture
def screen(tmp_path, monkeypatch):
    """Build a directory, ordered job list and settings without opening a device."""
    monkeypatch.setattr(_durable, "_library", lambda: None)
    inputs, out = tmp_path / "ligands", tmp_path / "out"
    inputs.mkdir()
    out.mkdir()
    args = SimpleNamespace(
        out_dir=out, receptor=tmp_path / "receptor", config=tmp_path / "box",
        streams=3, seed=42, batch=64, quiet=True, resume=False, ligand_dir=inputs,
    )
    args.receptor.write_bytes(b"receptor")
    args.config.write_bytes(b"config")
    jobs = []
    for i in range(3):
        source = inputs / f"ligand{i}.pdbqt"
        source.write_bytes(_input(i, 65 if i == 0 else 1))
        jobs.append((str(source), str(out / f"ligand{i}_out.pdbqt")))
    return args, jobs


def _run(args, jobs):
    return _durable.Results(args, jobs, Search(starts=512), "parts", 10, 16)


def _batch(jobs):
    """Give each synthetic result the same parsed object as its input group."""
    group, docked = [], []
    for i, (src, path) in enumerate(jobs):
        ligand = read_ligand(src)
        pose = Pose(ligand.coords + np.float32(0.25), -7.123456 - i, -7, 0, 0, 0)
        group.append((ligand, src, path))
        docked.append(Result(ligand, [pose], {}))
    return group, docked


def test_resume_partial_run_and_csv_order(screen, tmp_path):
    """Return groups out of input order, recover a missing pose and skip completed work."""
    args, jobs = screen
    scores = args.out_dir / "scores.csv"
    group, docked = _batch(jobs[::-2])
    with _run(args, jobs) as run:
        with ThreadPoolExecutor(max_workers=1) as commits:
            commits.submit(run.save, group, docked).result()
        with pytest.raises(RuntimeError, match="Not all ligands"):
            run.finish()
        assert run.db.execute("SELECT n FROM blocks").fetchall() == [(2,)]
        assert set(run.records) == {jobs[0][0], jobs[2][0]}
        assert not scores.exists()
        first = Path(run.records[jobs[0][0]][0])
        assert first.parent.name == "part-00"
        reference = tmp_path / "expected.pdbqt"
        docked[1].write(reference)
        assert first.read_bytes() == reference.read_bytes()
    first.unlink()

    args.resume = True
    with _run(args, jobs) as run:
        assert first.read_bytes() == reference.read_bytes()
        pending = [job for job in jobs if job[0] not in run.records]
        assert pending == [jobs[1]]
        run.save(*_batch(pending))
        run.finish()
        assert Path(run.records[jobs[1][0]][0]).parent.name == "part-01"
    with scores.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == list(cli._SCORE_COLUMNS)
    assert rows[1:] == [[src, str(run.records[src][1]), run.records[src][0], "ok", "", ""]
                        for src, _ in jobs]
    assert float(rows[1][1]) == docked[1].poses[0].affinity
    original = scores.stat().st_mtime_ns
    with _run(args, jobs) as complete:
        assert complete.records == run.records
        assert list(complete.records) == list(run.records) == [src for src, _ in jobs]
        complete.finish()
    assert scores.stat().st_mtime_ns == original


def test_parts_rotation_and_path_keys(screen):
    """The benchmark uses ten writers, assigning up to sixteen rows per part."""
    args, _ = screen
    jobs = []
    for i in range(17):
        path = args.ligand_dir / f"case{i}.pdbqt"
        path.write_bytes(_input(i))
        jobs.append((path, args.out_dir / f"case{i}_out.pdbqt"))
    with _run(args, jobs) as run:
        run.save(*_batch(jobs))
        run.finish()
    assert len(list(args.out_dir.glob("part-*"))) == 10
    assert len(list((args.out_dir / "part-00").glob("*.pdbqt"))) == 16
    assert len(list((args.out_dir / "part-01").glob("*.pdbqt"))) == 1
    args.resume = True
    with _run(args, jobs) as recovered:
        assert recovered.records == run.records


@pytest.mark.parametrize("change", ["committed", "box", "receptor", "order", "seed"])
def test_resume_validates_committed_inputs_and_signature_before_repair(screen, change):
    args, jobs = screen
    with _run(args, jobs) as run:
        run.save(*_batch(jobs[:1]))
    missing = Path(run.records[jobs[0][0]][0])
    missing.unlink()
    args.resume = True
    if change == "order":
        jobs.reverse()
    elif change == "seed":
        args.seed += 1
    else:
        path = {"committed": Path(jobs[0][0]),
                "box": args.config, "receptor": args.receptor}[change]
        info = path.stat()
        path.write_bytes(path.read_bytes()[:-1] + b"x")
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    with pytest.raises(ValueError, match="differ from checkpoint|Previously docked input changed"):
        with _run(args, jobs):
            pytest.fail("Resumed with different inputs")
    assert not missing.exists()


@pytest.mark.parametrize("conflict", ["prefix", "different", "scores", "untracked"])
def test_resume_refuses_conflicts_before_repair(screen, conflict):
    args, jobs = screen
    with _run(args, jobs) as run:
        run.save(*_batch(jobs))
        run.finish()
    missing, other = [Path(run.records[src][0]) for src, _ in jobs[:2]]
    missing.unlink()
    if conflict == "scores":
        other = args.out_dir / "scores.csv"
    if conflict == "untracked":
        other = other.with_name("unknown_out.pdbqt")
    data = other.read_bytes()[:30] if conflict == "prefix" else b"unrelated"
    other.write_bytes(data)
    args.resume = True
    with pytest.raises(ValueError, match="differs|Unexpected pose"):
        with _run(args, jobs):
            pytest.fail("Accepted conflicting files")
    assert other.read_bytes() == data
    assert not missing.exists()


def test_writer_failure_after_commit_is_recoverable(screen, monkeypatch):
    args, jobs = screen
    with _run(args, jobs) as run:
        def fail(block):
            raise OSError("disk full")

        monkeypatch.setattr(run.form, "publish", fail)
        run.save(*_batch(jobs))
        with pytest.raises(OSError, match="disk full"):
            run.finish()
        with pytest.raises(RuntimeError, match="pose writer failed"):
            run.finish()
    assert not (args.out_dir / "scores.csv").exists()
    args.resume = True
    with _run(args, jobs) as restored:
        assert restored.records == run.records
        assert all(Path(path).is_file() for path, _ in restored.records.values())
        restored.finish()


def test_transaction_failure_does_not_publish(screen):
    args, jobs = screen
    with _run(args, jobs) as run:
        run.db.execute("PRAGMA query_only=ON")
        with pytest.raises(RuntimeError, match="Cannot commit"):
            run.save(*_batch(jobs))
        assert not run.records and not run.pending
        assert run.db.execute("SELECT COUNT(*) FROM blocks").fetchone() == (0,)
    assert not list(args.out_dir.glob("part-*/*.pdbqt"))


def test_only_committed_inputs_are_read_on_resume(screen, monkeypatch):
    """A native record already has all digest bytes. Never open pending inputs."""
    args, jobs = screen
    group, docked = _batch(jobs[:1])
    source = Path(jobs[0][0])
    raw = source.read_bytes()
    docked[0].ligand._raw = raw
    reads = []
    import builtins
    import io

    def track(opener):
        def recording(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and Path(path).parent == source.parent:
                reads.append(Path(path))
            return opener(path, *args, **kwargs)
        return recording

    monkeypatch.setattr(builtins, "open", track(builtins.open))
    monkeypatch.setattr(io, "open", track(io.open))
    with _run(args, jobs) as run:
        run.save(group, docked)
        record = next(_groupstore.groups(run.db))[0]
        assert record[4] == hashlib.sha256(raw).digest()
    assert not reads
    args.resume = True
    with _run(args, jobs) as restored:
        assert restored.records == run.records
    assert reads == [source]


@pytest.mark.parametrize("failure", ["missing", "duplicate", "pose", "source", "nan", "coordinates"])
def test_invalid_group_never_partially_commits(screen, failure):
    args, jobs = screen
    group, docked = _batch(jobs)
    with _run(args, jobs) as run:
        if failure == "missing":
            docked.pop()
        elif failure == "duplicate":
            group[-1], docked[-1] = group[0], docked[0]
        elif failure == "pose":
            docked[-1].poses *= 2
        elif failure == "source":
            Path(jobs[-1][0]).write_bytes(_input(8))
        elif failure == "coordinates":
            docked[-1].poses[0].coords[0, 0] = np.nan
        else:
            pose = docked[-1].poses[0]
            docked[-1].poses[0] = replace(pose, affinity=float("nan"))
        with pytest.raises(ValueError):
            run.save(group, docked)
        assert not run.records and not run.pending
        assert run.db.execute("SELECT COUNT(*) FROM blocks").fetchone() == (0,)


@pytest.mark.parametrize("corruption", ["crc", "truncated", "suffix", "index", "path", "duplicate"])
def test_corrupt_journal_cannot_restore_any_pose(screen, corruption):
    """Even a well-framed entry with a forged path must never direct a write."""
    args, jobs = screen
    outside = args.out_dir.parent / "elsewhere.pdbqt"
    with _run(args, jobs) as run:
        run.save(*_batch(jobs))
        run.finish()
        entries = next(_groupstore.groups(run.db))
        index, source, path, score, digest, pose = entries[-1]
        if corruption == "index":
            index = len(jobs)
        if corruption == "path":
            path = str(outside)
        entries[-1] = index, source, path, score, digest, pose
        if corruption == "duplicate":
            entries[-1] = entries[0]
        count, crc, data = _groupstore.pack(entries)
        if corruption == "crc":
            crc ^= 1
        if corruption in ("truncated", "suffix"):
            data = data[:10] if corruption == "truncated" else data + b"x"
            crc = zlib.crc32(data)
        with run.db:
            run.db.execute("UPDATE blocks SET n=?, crc=?, data=?", (count, crc, data))
    missing = Path(run.records[jobs[0][0]][0])
    missing.unlink()
    args.resume = True
    with pytest.raises(ValueError, match="checkpoint"):
        with _run(args, jobs):
            pytest.fail("Corrupt journal was accepted")
    assert not missing.exists() and not outside.exists()


def test_lock_and_failed_open_release(screen):
    args, jobs = screen
    resume = SimpleNamespace(**{**vars(args), "resume": True})
    with _run(args, jobs):
        with pytest.raises(OSError, match="lock checkpoint"):
            with _run(resume, jobs):
                pytest.fail("Concurrent writer acquired the same run")
    with _run(resume, jobs) as restored:
        assert restored.records == {}


@pytest.mark.parametrize("target", ["scores.csv", "ligand0_out.pdbqt"])
def test_file_appearing_during_atomic_publication_is_preserved(screen, monkeypatch, target):
    args, jobs = screen
    install = _durable._install
    created = []

    def race(temp, destination):
        if Path(destination).name == target:
            assert Path(temp).read_bytes().endswith(os.linesep.encode() if target.endswith("pdbqt")
                                                    else b"\r\n")
            Path(destination).write_bytes(b"other process")
            created.append(Path(destination))
        install(temp, destination)

    monkeypatch.setattr(_durable, "_install", race)
    with _run(args, jobs) as run:
        run.save(*_batch(jobs))
        with pytest.raises(FileExistsError):
            run.finish()
    assert len(created) == 1 and created[0].read_bytes() == b"other process"
    assert not list(args.out_dir.rglob(".shoal-*"))
    if target != "scores.csv":
        assert not (args.out_dir / "scores.csv").exists()


@pytest.mark.parametrize("written", [1, 3])
def test_native_batch_gets_final_paths(screen, monkeypatch, written):
    """Bind the expected CPU ABI and recover any unpublished tail after a short write."""
    args, jobs = screen
    calls = []

    def publish(n, paths, poses, lengths):
        names = [os.fsdecode(paths[i]) for i in range(n)]
        calls.append(names)
        for i in range(written):
            assert len(poses[i]) == lengths[i]
            with open(names[i], "xb") as stream:
                stream.write(poses[i])
        return written

    monkeypatch.setattr(_durable, "_library", lambda: SimpleNamespace(publish_many=publish))
    with _run(args, jobs) as run:
        assert publish.argtypes == [ct.c_int, ct.POINTER(_durable._PATH),
                                    ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_int)]
        assert publish.restype is ct.c_int
        run.save(*_batch(jobs))
        if written == len(jobs):
            run.finish()
        else:
            with pytest.raises(OSError, match="Could not publish pose"):
                run.finish()
    assert calls == [[run.records[src][0] for src, _ in jobs]]
    assert len(list(args.out_dir.rglob("*.pdbqt"))) == written
    assert (args.out_dir / "scores.csv").exists() == (written == len(jobs))
    monkeypatch.setattr(_durable, "_library", lambda: None)
    args.resume = True
    with _run(args, jobs) as recovered:
        recovered.finish()
    assert len(list(args.out_dir.rglob("*.pdbqt"))) == len(jobs)


def test_verification_order_across_multiple_resumes(screen, monkeypatch):
    """Interleave original and resumed groups, then check actual file read order."""
    args, jobs = screen
    sources = [src for src, _ in jobs]
    with _run(args, jobs) as run:
        run.save(*_batch(jobs[::-2]))
    reads = []
    digest = _durable._digest

    def track(path):
        if path in sources:
            reads.append(path)
        return digest(path)

    monkeypatch.setattr(_durable, "_digest", track)
    args.resume = True
    with _run(args, jobs) as run:
        assert reads == list(run.records) == sources[::2]
        run.save(*_batch(jobs[1:2]))
        run.finish()
        assert list(run.records) == sources
    reads.clear()
    with _run(args, jobs) as run:
        assert reads == list(run.records) == sources
        run.finish()


def test_native_encoder_and_exclusive_batch_publication(tmp_path):
    """Exercise the optional CPU host exports with a native input and a delegated one."""
    from shoal import _cuda_host

    lib = _cuda_host._library()
    if lib is None or not hasattr(lib, "format_top") or not hasattr(lib, "publish_many"):
        pytest.skip("Build the optional CPU host with checkpoint support")
    formatter = _durable.Formatter()
    assert formatter.encode is not None and formatter.send is not None
    sample = Path(__file__).resolve().parents[1] / "examples" / "p69.pdbqt"
    native = _cuda_host.host_window([(sample, None)])[0]
    assert native is not None
    delegated = tmp_path / "delegated.pdbqt"
    delegated.write_bytes(_input(1, 65))
    destinations = []
    for i, (source, ligand) in enumerate([(sample, native), (delegated, read_ligand(delegated))]):
        path = tmp_path / f"test {i}.pdbqt"
        pose = Pose(ligand.coords + np.float32(0.125), -7.234567, -7, 0, 0, 0)
        result = Result(ligand, [pose], {})
        # Only the delegated record needs to read its source while encoding.
        digest, payload = formatter.encode_result(result, source if i else tmp_path / "unused", path)
        assert digest == hashlib.sha256(source.read_bytes()).digest()
        expected = tmp_path / f"reference{i}.pdbqt"
        result.write(expected)
        assert payload == expected.read_bytes()
        destinations.append((str(path), payload))
    formatter.publish(destinations)
    assert all(Path(path).read_bytes() == pose for path, pose in destinations)
    with pytest.raises(OSError, match="Could not publish pose"):
        formatter.publish([(destinations[0][0], b"other bytes")])
    assert Path(destinations[0][0]).read_bytes() == destinations[0][1]
    assert not list(tmp_path.glob(".shoal-*"))


def test_checkpoint_keeps_completed_empty_output_as_conflict(screen):
    """A final scores.csv means an empty pose was modified after publication."""
    args, jobs = screen
    with _run(args, jobs) as run:
        run.save(*_batch(jobs))
        run.finish()
    path = Path(run.records[jobs[0][0]][0])
    path.write_bytes(b"")
    args.resume = True
    with pytest.raises(ValueError, match="differs from checkpoint"):
        with _run(args, jobs):
            pytest.fail("A completed output was replaced")
    assert path.read_bytes() == b""
    assert not list((args.out_dir / ".shoal").glob("empty-*"))


@pytest.mark.skipif(os.name != "nt", reason="Windows interrupted CREATE_NEW")
def test_resume_empty_committed_poses(screen):
    """Two interrupted writers can leave empty names in separate parts."""
    args, jobs = screen
    with _run(args, jobs) as run:
        for job in jobs[:2]:
            run.save(*_batch([job]))
    paths = [Path(run.records[src][0]) for src, _ in jobs[:2]]
    expected = [p.read_bytes() for p in paths]
    for path in paths:
        path.write_bytes(b"")
    args.resume = True
    with _run(args, jobs) as resumed:
        assert [p.read_bytes() for p in paths] == expected
        assert list(resumed.records) == [src for src, _ in jobs[:2]]
        resumed.save(*_batch(jobs[2:]))
        resumed.finish()
    backups = list((args.out_dir / ".shoal").glob("empty-*/*"))
    assert sorted(p.name for p in backups) == sorted(p.name for p in paths)
    assert all(p.read_bytes() == b"" for p in backups)
    with _run(args, jobs) as complete:
        complete.finish()
    assert [p.read_bytes() for p in paths] == expected


@pytest.mark.parametrize("conflict", ["untracked", "nonempty", "input", "linked"])
def test_validate_before_empty_repair(screen, conflict):
    """An empty file must not bypass other checkpoint integrity checks."""
    args, jobs = screen
    with _run(args, jobs) as run:
        run.save(*_batch(jobs[:2]))
    first, other = [Path(run.records[src][0]) for src, _ in jobs[:2]]
    first.write_bytes(b"")
    if conflict == "untracked":
        other.with_name("stray.pdbqt").write_bytes(b"")
    elif conflict == "nonempty":
        other.write_bytes(b"X")
    elif conflict == "input":
        Path(jobs[1][0]).write_bytes(b"changed")
    else:
        os.link(first, args.out_dir / "hardlink")
    args.resume = True
    with pytest.raises(ValueError, match="differs|unexpected|Unexpected|changed"):
        with _run(args, jobs):
            pytest.fail("Accepted conflicting files")
    assert first.read_bytes() == b""
    assert not list((args.out_dir / ".shoal").glob("empty-*"))


def test_group_commit_keeps_rows_and_writer_rotation(screen):
    """A restart can rebuild several separately indexed returns from one commit."""
    args, jobs = screen
    with _run(args, jobs) as run:
        statements = []
        run.db.set_trace_callback(statements.append)
        assert run.db.execute("PRAGMA synchronous").fetchone() == (2,)
        run.save_many([_batch(jobs[:1]), _batch(jobs[1:])])
        assert statements.count("COMMIT") == 1
        assert run.db.execute("SELECT n FROM blocks ORDER BY rowid").fetchall() == [(1,), (2,)]
        assert run.lane == 2
        run._drain()
        first, second = [Path(run.records[job[0]][0]) for job in jobs[:2]]
        assert first.parent.name == "part-00" and second.parent.name == "part-01"
        contents = first.read_bytes(), second.read_bytes()
        first.unlink()
        second.unlink()

    args.resume = True
    with _run(args, jobs) as recovered:
        assert recovered.lane == 2
        recovered.finish()
    assert (first.read_bytes(), second.read_bytes()) == contents


def test_group_commit_rolls_back_all_rows(screen):
    """Even a failure on the second insert must not acknowledge the first."""
    args, jobs = screen
    with _run(args, jobs) as run:
        run.db.execute("CREATE TRIGGER stop BEFORE INSERT ON blocks WHEN NEW.n = 2 "
                       "BEGIN SELECT RAISE(ABORT, 'simulated I/O fault'); END")
        with pytest.raises(RuntimeError, match="Cannot commit"):
            run.save_many([_batch(jobs[:1]), _batch(jobs[1:])])
        assert run.db.execute("SELECT COUNT(*) FROM blocks").fetchone() == (0,)
        assert not run.records and run.lane == 0 and not run.pending
        assert not list(args.out_dir.glob("part-*/*.pdbqt"))


def test_group_commit_duplicate_input_before_write(screen):
    """Reject repeated input indices across distinct returns in the same transaction."""
    args, jobs = screen
    with _run(args, jobs) as run:
        with pytest.raises(ValueError, match="duplicate"):
            run.save_many([_batch(jobs[:2]), _batch(jobs[1:])])
        assert not run.records and run.lane == 0 and not run.pending
        assert run.db.execute("SELECT COUNT(*) FROM blocks").fetchone() == (0,)


def test_ready_queue_commits_without_wait_and_drains_in_order():
    """An isolated return starts saving before a second arrives. Backlog shares a commit."""
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue
    from threading import Event
    from shoal._stream_cli import _save_ready

    waiting, release = Event(), Event()
    queue, writes = Queue(), []

    def save_many(items):
        writes.append(items)
        if len(writes) == 1:
            waiting.set()
            assert release.wait(5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = pool.submit(_save_ready, queue, SimpleNamespace(save_many=save_many))
        queue.put(1)
        try:
            assert waiting.wait(5)
            for item in range(2, 8):
                queue.put(item)
        finally:
            queue.put(None)
            release.set()
        writer.result(timeout=5)
    assert writes == [[1], [2, 3, 4, 5], [6, 7]]
