"""Checkpoint single-pose throughput screens and publish individual PDBQTs.

One producer commits small sets of GPU returns before handing their bytes to
bounded writer queues. Only the SQLite transaction acknowledges completed work.
Resume verifies the bytes of every committed input. Keep unstarted inputs
immutable too. The run signature covers only their ordered paths.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
import csv
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
from tempfile import NamedTemporaryFile, mkdtemp

import numpy as np

from . import __version__, cli
from ._cuda_host import _PATH, _library, _output, _path
from ._groupstore import MAX_POSE_BYTES, groups, pack


def _digest(path):
    """Hash file contents, including changes that preserve size and timestamps."""
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(262144), b""):
            digest.update(data)
    return digest.digest()


def _signature(args, jobs, search, layout):
    """Check the ordered library paths without a second ligand read at startup."""
    inputs = hashlib.sha256()
    for source, _ in jobs:
        inputs.update(os.fsencode(source) + b"\0")
    setup = {k: str(v) for k, v in vars(args).items() if k not in ("quiet", "resume")}
    sources = sorted(p for p in Path(__file__).parent.iterdir()
                     if p.suffix in (".py", ".cl", ".cuh"))
    record = [__version__, layout, setup, repr(search), inputs.hexdigest(), _digest(args.receptor).hex(),
              _digest(args.config).hex() if args.config else None,
              [(p.name, _digest(p).hex()) for p in sources]]
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _check_path(path, *, directory=False):
    """Allow missing paths, rejecting links, junctions and unexpected file types."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    check = stat.S_ISDIR if directory else stat.S_ISREG
    if (not check(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Unsafe checkpoint path: {path}")
    return True


def _install(temporary, destination):
    """Publish a closed sibling file atomically, with no replace-on-race window."""
    if os.name == "nt":
        os.rename(temporary, destination)  # Windows rename refuses existing names.
    else:
        os.link(temporary, destination)  # POSIX rename would replace an existing file.


@contextmanager
def _temporary(destination, **options):
    """Clean up only the temporary file created by this call."""
    pending = NamedTemporaryFile(dir=os.path.dirname(destination), prefix=".shoal-",
                                 delete=False, **options)
    try:
        with pending:
            yield pending
    finally:
        Path(pending.name).unlink(missing_ok=True)


@contextmanager
def _locked(path):
    """Keep a single writer for a local checkpoint or a shared scratch run."""
    _check_path(path)
    with path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise OSError(f"Cannot lock checkpoint, another screen may be running: {path}") from exc
        yield


class Formatter:
    """Use the native top-pose encoder when available and Ligand.model otherwise."""

    def __init__(self):
        self.encode = self.send = None
        lib = _library()
        if lib is not None and hasattr(lib, "format_top"):
            self.buffer = ct.create_string_buffer(MAX_POSE_BYTES)
            # The formatter does bounded CPU work only. Keep the GIL for this small call.
            prototype = ct.PYFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_int, ct.c_char_p,
                                      ct.c_int, ct.c_char_p, ct.c_void_p, ct.c_int)
            self.encode = prototype(("format_top", lib))
        if lib is not None and hasattr(lib, "publish_many"):
            self.send = lib.publish_many
            self.send.argtypes = [ct.c_int, ct.POINTER(_PATH), ct.POINTER(ct.c_char_p),
                                  ct.POINTER(ct.c_int)]
            self.send.restype = ct.c_int

    def encode_result(self, result, source, path):
        """Return the SHA-256 of the original PDBQT and its complete top pose."""
        if result.flex is not None or result.scoring is not None or len(result.poses) != 1:
            raise ValueError("Expected one rigid, unrescored Vina pose")
        ligand, pose = result.ligand, result.poses[0]
        if (pose.cnn_score is not None or pose.cnn_affinity is not None
                or pose.flex_coords is not None or not 1 <= len(ligand.coords) <= 128
                or len(ligand.axes) > 32 or pose.coords.shape != (len(ligand.coords), 3)
                or not all(map(math.isfinite, (pose.affinity, pose.rmsd_lower, pose.rmsd_upper)))):
            raise ValueError(f"Invalid throughput pose for {source}")
        entry = _output(result, path) if self.encode is not None else None
        if entry is not None:
            _, raw, header, xyz = entry
            size = self.encode(self.buffer, len(self.buffer), raw, len(raw), header,
                               xyz.ctypes.data, len(xyz))
            if not 0 < size <= len(self.buffer):
                raise ValueError(f"Could not format pose for {source}")
            payload = self.buffer[:size]
        else:
            # The native formatter checks finiteness while encoding the XYZ fields.
            if not np.isfinite(pose.coords).all():
                raise ValueError(f"Nonfinite coordinates for {source}")
            # Python-parsed ligands don't keep the original bytes. Match Result.write,
            # including preservation of non-ASCII remarks and platform newlines.
            raw = getattr(ligand, "_raw", None)
            if raw is None:
                raw = Path(source).read_bytes()
            if not raw or raw.decode("utf-8-sig").splitlines() != ligand.lines:
                raise ValueError(f"Input differs from the parsed ligand: {source}")
            model = ligand.model(pose.coords, 1, pose.affinity, pose.rmsd_lower, pose.rmsd_upper,
                                 cnn_score=pose.cnn_score, cnn_affinity=pose.cnn_affinity)
            payload = model.replace("\n", os.linesep).encode("utf-8")
        # Keep the commit thread from dropping the GIL for each >2 KiB ligand.
        checksum = hashlib.sha256()
        for start in range(0, len(raw), 2000):
            checksum.update(raw[start:start + 2000])
        return checksum.digest(), payload

    def publish(self, block):
        """Publish one committed batch, using exclusive atomic installs on both paths."""
        _check_path(os.path.dirname(block[0][0]), directory=True)
        if self.send is not None:
            paths, poses = zip(*block)
            n = len(block)
            written = self.send(n, (_PATH * n)(*map(_path, paths)),
                                (ct.c_char_p * n)(*poses), (ct.c_int * n)(*map(len, poses)))
            if written != n:
                failed = paths[written] if 0 <= written < n else paths[0]
                raise OSError(f"Could not publish pose: {failed}")
            return

        for path, pose in block:
            with _temporary(path, mode="wb") as stream:
                stream.write(pose)
                stream.close()
                _install(stream.name, path)


class Results:
    """Manage one exclusive run and its input-ordered index of committed poses.

    The stream runner uses a single commit thread. Wait for it before calling
    finish on the main thread. File writers never touch the SQLite connection.
    """

    def __init__(self, args, jobs, search, layout, writers, chunk, *, packed=None):
        if layout != "parts" or not 1 <= writers <= 10 or not 1 <= chunk <= 64:
            raise ValueError("Invalid checkpoint output layout")
        if not 1 <= args.batch <= 64:
            raise ValueError("Checkpoint support requires --batch 1 through 64")
        self.args = args
        self.packed = packed
        self.jobs = jobs
        self.search = search
        self.root = Path(args.out_dir)
        self.stage = self.root / ".shoal"
        self.summary = self.root / "scores.csv"
        self.parts = [self.root / f"part-{i:02d}" for i in range(writers)]
        self.prefixes = [os.path.join(part, "") for part in self.parts]
        self.chunk = chunk
        self.lane = 0
        self.pos = {src: i for i, (src, _) in enumerate(jobs)}
        self.names = [os.path.basename(path) for _, path in jobs]
        if (not jobs or len(self.pos) != len(jobs)
                or len(set(map(os.path.normcase, self.names))) != len(jobs)
                or any(not name.lower().endswith(".pdbqt") for name in self.names)):
            raise ValueError("Expected unique ligand inputs and individual PDBQT outputs")
        self.records = {}
        self.pending = deque()
        self.failed = False
        self.stack = ExitStack()

    def __enter__(self):
        """Acquire the run lock and validate the checkpoint before accepting results."""
        try:
            self._open()
        except BaseException as exc:
            self.stack.close()
            if isinstance(exc, sqlite3.Error):
                raise RuntimeError(f"Cannot open checkpoint: {exc}") from exc
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        """Join every writer before closing SQLite and releasing the run lock."""
        with self.stack:
            if exc_type is None:
                self._drain()

    def _lock(self):
        """Hold a nonblocking, process-wide filesystem lock for the run lifetime."""
        self.stack.enter_context(_locked(self.stage / "lock"))

    def _open(self):
        """Initialize a fresh WAL or check the signature of an existing journal."""
        resume = self.args.resume
        dbfile = self.stage / "results.sqlite"
        _check_path(self.root, directory=True)
        _check_path(self.stage, directory=True)
        if resume != _check_path(dbfile):
            raise ValueError("Use a fresh output directory or --resume with an existing checkpoint")
        if not resume:
            self.stage.mkdir(parents=True)
        self._lock()
        for suffix in ("-wal", "-shm", "-journal"):
            _check_path(str(dbfile) + suffix)
        for part in self.parts:
            _check_path(part, directory=True)
        if _check_path(self.summary) and not resume:
            raise ValueError(f"Existing score summary: {self.summary}")

        signature = _signature(self.args, self.jobs, self.search,
                               ("parts", len(self.parts), self.chunk))
        db = sqlite3.connect(dbfile, timeout=15, check_same_thread=False)
        self.db = self.stack.enter_context(closing(db))
        db.execute("PRAGMA page_size=8192")
        if db.execute("PRAGMA journal_mode=WAL").fetchone() != ("wal",):
            raise RuntimeError("Checkpointing requires a local disk with SQLite WAL support")
        db.execute("PRAGMA synchronous=FULL")
        # Keep each WAL maintenance pass small (about 8 MiB at 8 KiB per page).
        # This threshold controls when pages are copied, not transaction durability.
        db.execute("PRAGMA wal_autocheckpoint=1024")
        if resume:
            if db.execute("SELECT signature FROM run").fetchmany(2) != [(signature,)]:
                raise ValueError("Inputs, build, device, search settings or layout differ from checkpoint")
        else:
            with db:
                db.execute("CREATE TABLE run(signature TEXT NOT NULL)")
                db.execute("INSERT INTO run VALUES (?)", (signature,))
                db.execute("CREATE TABLE blocks(n INTEGER NOT NULL, crc INTEGER NOT NULL, "
                           "data BLOB NOT NULL)")

        self.form = Formatter()
        if self.packed is not None:
            # ZIP publication consumes the journal directly, with no loose pose files.
            if resume:
                for i, record in enumerate(self._journal()):
                    if record is not None:
                        source = self.jobs[i][0]
                        path, score, digest, _ = record
                        if self.packed.digest(source) != digest:
                            raise ValueError(f"Previously docked input changed: {source}")
                        self.records[source] = (path, score)
            return
        self.workers = [self.stack.enter_context(ThreadPoolExecutor(max_workers=1))
                        for _ in self.parts]
        for part in self.parts:
            part.mkdir(exist_ok=resume)
        if resume:
            self._recover()

    def _submit(self, lane, block):
        """Limit outstanding PDBQT buffers even when disk writes lag the search."""
        if len(self.pending) >= len(self.workers) * 6:
            self._wait()
        self.pending.append(self.workers[lane].submit(self.form.publish, block))

    def _wait(self):
        """A failed writer requires recovery, even if the caller retries finish."""
        try:
            self.pending.popleft().result()
        except BaseException:
            self.failed = True
            raise

    def _drain(self):
        while self.pending:
            self._wait()

    def _chunks(self, group, *, lane=None):
        """Use the same round-robin writer assignment on save and replay."""
        first = self.lane if lane is None else lane
        for start in range(0, len(group), self.chunk):
            yield (first + start // self.chunk) % len(self.parts), group[start:start + self.chunk]

    def _path(self, lane, index):
        return self.prefixes[lane] + self.names[index]

    def save(self, group, docked):
        """Synchronously checkpoint a single return."""
        self.save_many([(group, docked)])

    def save_many(self, returns):
        """Commit several returns in order with one durable WAL flush.

        Keep each return in its own row so recovery uses the same round-robin
        assignment even if interrupted after commit and before publication.
        No output or progress is visible until the entire transaction succeeds.
        """
        if not 1 <= len(returns) <= 4:
            raise ValueError("Invalid number of checkpoint groups")
        entries, blocks, rows = [], [], []
        seen = set()
        for group, docked in returns:
            if not 1 <= len(group) <= self.args.batch:
                raise ValueError("Invalid checkpoint group size")
            start = len(entries)
            pairs = list(zip(group, docked, strict=True))
            next_lane = (self.lane + len(blocks)) % len(self.parts)
            for lane, items in self._chunks(pairs, lane=next_lane):
                block = []
                for (ligand, source, planned), result in items:
                    index = self.pos.get(source)
                    if (index is None or self.jobs[index][1] != planned or result.ligand is not ligand
                            or source in seen or source in self.records):
                        raise ValueError(f"Unexpected or duplicate result: {source}")
                    seen.add(source)
                    path = self._path(lane, index)
                    digest, pose = self.form.encode_result(result, source, path)
                    entries.append((index, source, path, float(result.poses[0].affinity), digest, pose))
                    block.append((path, pose))
                blocks.append((lane, block))
            rows.append(pack(entries[start:]))
        try:
            with self.db:
                self.db.executemany("INSERT INTO blocks VALUES (?, ?, ?)", rows)
        except sqlite3.Error as exc:
            raise RuntimeError(f"Cannot commit results: {exc}") from exc

        self.lane = (self.lane + len(blocks)) % len(self.parts)
        for _, source, path, score, _, _ in entries:
            self.records[source] = (path, score)
        if not getattr(self.args, "quiet", False):
            cli._log(f"Committed {len(self.records)}/{len(self.jobs)}")
        if self.packed is None:
            for lane, block in blocks:
                self._submit(lane, block)

    def _journal(self):
        """Replay writer rotation while indexing digests by original input position."""
        ordered = [None] * len(self.jobs)
        for group in groups(self.db):
            for lane, items in self._chunks(group):
                for index, source, path, score, digest, pose in items:
                    if index >= len(ordered):
                        raise ValueError("Invalid checkpoint input index")
                    key = self.jobs[index][0]
                    if (source != os.fspath(key) or ordered[index] is not None
                            or path != self._path(lane, index)):
                        raise ValueError(f"Invalid checkpoint record for {key}")
                    ordered[index] = (path, score, digest, hashlib.sha256(pose).digest())
            self.lane = (lane + 1) % len(self.parts)
        return ordered

    def _recover(self):
        """Verify committed inputs and outputs in job order before any repairs."""
        missing = set()
        empty = []
        for index, record in enumerate(self._journal()):
            if record is None:
                continue
            key = self.jobs[index][0]
            path, score, digest, pose_digest = record
            if _digest(key) != digest:
                raise ValueError(f"Previously docked input changed: {key}")
            if not _check_path(path):
                missing.add(index)
            elif _digest(path) != pose_digest:
                # A Windows process can be killed between CREATE_NEW and
                # marking the handle for rollback. Only an empty, committed
                # path in an unfinished run can be such a placeholder.
                info = os.lstat(path)
                if (os.name != "nt" or info.st_size or info.st_nlink != 1
                        or _check_path(self.summary)):
                    raise ValueError(f"Existing output differs from checkpoint: {path}")
                empty.append((path, info))
                missing.add(index)
            self.records[key] = (path, score)

        expected = {path for path, _ in self.records.values()}
        for part in self.parts:
            with os.scandir(part) as files:
                for entry in files:
                    if entry.name.lower().endswith(".pdbqt") and entry.path not in expected:
                        raise ValueError(f"Unexpected pose in checkpoint directory: {entry.path}")
        if _check_path(self.summary):
            self._scores(verify=True)

        if empty:
            self._preserve_empty(empty)

        # Reread only if needed. Retain no library-sized collection of pose bytes.
        if missing:
            self.lane = 0
            for group in groups(self.db):
                for lane, items in self._chunks(group):
                    block = [(self._path(lane, i), pose) for i, _, _, _, _, pose in items
                             if i in missing]
                    if block:
                        self._submit(lane, block)
                self.lane = (lane + 1) % len(self.parts)
            self._drain()
        if not getattr(self.args, "quiet", False):
            cli._log(f"Recovered {len(self.records)} committed poses. "
                     f"Remaining inputs: {len(self.jobs) - len(self.records)}")

    def _preserve_empty(self, empty):
        """Move interrupted Windows placeholders aside only after full validation."""
        folder = Path(mkdtemp(dir=self.stage, prefix="empty-"))
        for path, original in empty:
            if not _check_path(path):
                continue  # Already missing. The journal will supply its bytes.
            info = os.lstat(path)
            if info.st_size or info.st_nlink != 1 or not os.path.samestat(original, info):
                raise ValueError(f"Existing output differs from checkpoint: {path}")
            # Keep the original even in a race. Windows rename and replay
            # both refuse an existing destination. Never truncate in place.
            saved = folder / Path(path).name
            os.rename(path, saved)
            moved = os.lstat(saved)
            if (not _check_path(saved) or moved.st_size or moved.st_nlink != 1
                    or not os.path.samestat(original, moved)):
                raise ValueError(f"Output changed during recovery of {path}, saved at {saved}")
        if not getattr(self.args, "quiet", False):
            cli._log(f"Preserved empty Windows pose files in {folder}")

    def _scores(self, *, verify):
        """Validate an existing report or exclusively publish the ordered score table."""
        if len(self.records) != len(self.jobs):
            if verify:
                raise ValueError(f"Unexpected score summary for an incomplete run: {self.summary}")
            raise RuntimeError("Not all ligands could be processed. Committed results can be resumed.")
        with _temporary(self.summary, mode="w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(cli._SCORE_COLUMNS)
            for source, _ in self.jobs:
                path, score = self.records[source]
                writer.writerow((source, score, path, "ok", "", ""))
            stream.close()
            if verify:
                if _digest(self.summary) != _digest(stream.name):
                    raise ValueError(f"Existing score summary differs from checkpoint: {self.summary}")
            else:
                _install(stream.name, self.summary)

    def finish(self):
        """Expose scores.csv only after all expected PDBQTs have been written."""
        self._drain()
        if self.failed:
            raise RuntimeError("A pose writer failed. Use --resume to recover committed results.")
        if self.packed is None:
            self._scores(verify=self.args.resume and _check_path(self.summary))
        elif len(self.records) != len(self.jobs):
            raise RuntimeError("Missing poses in the scratch checkpoint")
        self.records = {src: self.records[src] for src, _ in self.jobs}
