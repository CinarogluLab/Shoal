"""Stage CUDA screens in bounded chunks and publish portable, verified ZIPs.

Keep the normal per-batch SQLite checkpoint on the node. A closed output
archive is the unit of recovery on shared storage. Only the main thread
touches CUDA. One reader and one publisher can overlap it by one chunk.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from copy import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import sqlite3
from uuid import UUID, uuid4
import zipfile
import zlib

from . import cli
from ._cuda_host import parse_buffers
from .ligand_index import _ordered_names
from .structure import _parse_torsion_tree
from ._durable import _check_path, _digest, _install, _locked, _signature, _temporary
from ._groupstore import groups
from ._stream_cli import _checkpointed


def _filename(name):
    """Require one portable filename per prepared ligand, never a link or path."""
    if (not os.path.normcase(name).endswith(".pdbqt")
            or len(name) <= 6 or any(c in name for c in "/\\:\0")
            or PureWindowsPath(name).is_reserved()):
        raise ValueError(f"Expected a flat library of named PDBQT files, got {name!r}")
    return name


class Library:
    """Keep just the directory listing or ZIP index and a bounded read window."""

    def __init__(self, args, stack):
        self.path = args.ligand_dir
        self.archive = None
        if args.ligand_archive is None:
            with os.scandir(self.path) as files:
                names = []
                for entry in files:
                    if os.path.normcase(entry.name).endswith(".pdbqt"):
                        if not entry.is_file(follow_symlinks=False):
                            raise ValueError(f"Expected a regular file: {entry.path}")
                        names.append(_filename(entry.name))
        else:
            # Read each member once over a buffered handle. No remote extraction tree.
            handle = stack.enter_context(self.path.open("rb", buffering=1024 * 1024))
            self.archive = stack.enter_context(zipfile.ZipFile(handle))
            names = []
            for member in self.archive.infolist():
                if (member.orig_filename != member.filename
                        or member.external_attr >> 28 not in (0, 8)
                        or member.flag_bits & 1 or member.file_size > 1024 * 1024
                        or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError(f"Unsupported PDBQT archive member: {member.filename!r}")
                names.append(_filename(member.filename))
        if not names or len(set(map(os.path.normcase, names))) != len(names):
            raise ValueError("Expected a nonempty library with distinct PDBQT names")
        self.names = (_ordered_names(self.path, names) if self.archive is None
                      else sorted(names, key=str.lower if os.name == "nt" else None))

    def read(self, name):
        """Read only an explicitly validated member, checking the ZIP CRC on read."""
        if self.archive is not None:
            return self.archive.read(name)
        return (self.path / name).read_bytes()

    def source(self, name):
        """Record the original source instead of an ephemeral node path."""
        if self.archive is not None:
            return f"{self.path}!/{name}"
        return str(self.path / name)


def _publish(source, target):
    """Flush a private sibling, check the transferred bytes, then install exclusively."""
    # One publisher under the shared run lock. A killed copy leaves this one
    # reserved name in .shoal, never a partial public archive.
    pending = target.parent / ".shoal" / "transfer.partial"
    if _check_path(pending):
        pending.unlink()
    try:
        with pending.open("xb") as tmp, source.open("rb") as stream:
            shutil.copyfileobj(stream, tmp, 1024 * 1024)
            tmp.flush()
            os.fsync(tmp.fileno())
        if _digest(pending) != _digest(source):
            raise OSError(f"Scratch transfer verification failed: {target}")
        _install(pending, target)
    finally:
        pending.unlink(missing_ok=True)


def _identity(args, search, library, marker):
    """Bind the shared run to this build and ordered inputs, independent of node."""
    setup = copy(args)
    setup.local_scratch = None
    signature = _signature(setup, ((n, None) for n in library.names), search, "zip-v1")
    if args.resume:
        if not _check_path(marker):
            raise ValueError("--resume needs an existing --local-scratch run in --out-dir")
        state = json.loads(marker.read_bytes())
        if not isinstance(state, dict) or state.get("signature") != signature:
            raise ValueError("Scratch inputs, build or settings differ from the original run")
        return UUID(str(state.get("run"))).hex
    token = uuid4().hex
    with _temporary(marker, mode="w", encoding="utf-8") as tmp:
        json.dump(dict(signature=signature, run=token), tmp)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.close()
        _install(tmp.name, marker)
    return token


def _workspace(root, token):
    """Use a private, run-specific directory. Never take ownership of an existing tree."""
    work = root / f"shoal-{token}"
    owner = work / ".owner"
    if _check_path(work, directory=True):
        if not _check_path(owner) or owner.read_bytes() != token.encode():
            raise ValueError(f"Unrecognized scratch directory: {work}")
    else:
        work.mkdir(mode=0o700)
        owner.write_bytes(token.encode())
    return work


class Staged:
    """Index one flat file on scratch by ligand name, avoiding small-file I/O."""

    def __init__(self, library, folder, names):
        _check_path(folder, directory=True)
        folder.mkdir(exist_ok=True)
        self.path = folder / "inputs.bin"
        if _check_path(self.path):
            self.path.unlink()  # Never reuse an interrupted copy as input.
        self.index = {}
        self.jobs = [(name, name[:-6] + "_out.pdbqt") for name in names]
        with self.path.open("xb", buffering=1024 * 1024) as stream:
            for name in names:
                data = library.read(name)
                self.index[name] = stream.tell(), len(data)
                stream.write(data)

    def _read(self, stream, name):
        """Read a whole ligand even when pending jobs skip committed positions."""
        offset, size = self.index[name]
        stream.seek(offset)
        data = stream.read(size)
        if len(data) != size:
            raise OSError(f"Incomplete staging file for {name}")
        return data

    def digest(self, name):
        """Verify committed input bytes against a newly staged library on resume."""
        with self.path.open("rb") as stream:
            return hashlib.sha256(self._read(stream, name)).digest()

    def load(self, jobs):
        """Parse one bounded read window, including the ordinary Python fallback."""
        with self.path.open("rb") as stream:
            buffers = [self._read(stream, name) for name, _ in jobs]
        ligands = parse_buffers(buffers)
        for i, ligand in enumerate(ligands):
            if ligand is None:
                lines = buffers[i].decode("utf-8-sig").splitlines()
                ligand = _parse_torsion_tree(lines, Path(jobs[i][0]))
                ligand._raw = buffers[i]
                ligands[i] = ligand
        return ligands


def _row(library, name, score, target):
    """Use ZIP!/member locators so moving off a node cannot invalidate the report."""
    member = f"poses/{name[:-6]}_out.pdbqt"
    return (library.source(name), score, f"{target}!/{member}", "ok", "", "")


def _archive(folder, names, target, token, library):
    """Stream the durable pose bytes to ZIP and emit the ordered chunk report."""
    dbpath = folder / "screen" / ".shoal" / "results.sqlite"
    rows = [None] * len(names)
    checks = [None] * len(names)
    bundle = folder / "results.zip"
    if _check_path(bundle):
        bundle.unlink()
    with zipfile.ZipFile(bundle, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        with closing(sqlite3.connect(dbpath.as_uri() + "?mode=ro", uri=True)) as db:
            for group in groups(db):
                for i, source, _, score, digest, pose in group:
                    if i >= len(names) or Path(source).name != names[i] or rows[i] is not None:
                        raise ValueError(f"Unexpected scratch checkpoint entry: {source}")
                    checks[i] = [digest.hex(), str(score), hashlib.sha256(pose).hexdigest()]
                    rows[i] = _row(library, names[i], str(score), target)
                    z.writestr(rows[i][2].rsplit("!/", 1)[1], pose)
        if None in rows:
            raise ValueError(f"Missing poses for {target}")
        report = io.StringIO(newline="")
        writer = csv.writer(report)
        writer.writerow(cli._SCORE_COLUMNS)
        writer.writerows(rows)
        z.writestr("scores.csv", report.getvalue())
        z.writestr("inputs.json", json.dumps([token, target.name, checks]))
    _publish(bundle, target)
    # The shared archive now contains every committed pose and score in this chunk.
    shutil.rmtree(folder)
    return rows


def _recover(target, names, token, library):
    """Check every saved pose, score and corresponding input before skipping a ZIP."""
    with zipfile.ZipFile(target) as z:
        record = json.loads(z.read("inputs.json"))
        if not (isinstance(record, list) and len(record) == 3
                and record[:2] == [token, target.name] and isinstance(record[2], list)
                and len(record[2]) == len(names)):
            raise ValueError(f"Unexpected scratch archive: {target}")
        report = csv.reader(io.StringIO(z.read("scores.csv").decode("utf-8"), newline=""))
        if next(report, None) != list(cli._SCORE_COLUMNS):
            raise ValueError(f"Invalid score header: {target}")
        rows = list(report)
        if len(rows) != len(names) or len(z.infolist()) != len(names) + 2:
            raise ValueError(f"Incomplete scratch archive: {target}")
        for row, name, check in zip(rows, names, record[2]):
            if len(row) != 6 or tuple(row) != _row(library, name, row[1], target):
                raise ValueError(f"Invalid score entry for {name} in {target}")
            pose = z.read(row[2].rsplit("!/", 1)[1])
            digest = hashlib.sha256(library.read(name)).hexdigest()
            if not pose or check != [digest, row[1], hashlib.sha256(pose).hexdigest()]:
                raise ValueError(f"Previously docked input, score or pose changed: {name}")
    return rows


def _pipeline(args, center, size, search, library, token, work, writer):
    """Overlap staging, one shared GPU session and ordered publication with backpressure."""
    n = args.scratch_chunk_size
    session = None
    total = len(library.names)
    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(1) as publisher:
        def prepare(start):
            """Schedule a single read window. Recovered ZIPs never reach CUDA."""
            names = library.names[start:start + n]
            folder = work / f"part-{start // n:06d}"
            target = args.out_dir / (folder.name + ".zip")
            if _check_path(target):
                if not args.resume:
                    raise ValueError(f"Unexpected scratch archive: {target}")
                return folder, names, target, reader.submit(_recover, target, names, token, library)
            return folder, names, target, reader.submit(Staged, library, folder, names)

        ready = prepare(0)
        previous = None
        for start in range(0, total, n):
            folder, names, target, task = ready
            chunk = task.result()
            if start + n < total:
                ready = prepare(start + n)
            dock = isinstance(chunk, Staged)
            if dock:
                local = copy(args)
                local.ligand_dir = folder
                local.ligand_archive = None
                local.out_dir = folder / "screen"
                local.resume = _check_path(local.out_dir, directory=True)
                if local.resume and not (local.out_dir / ".shoal" / "results.sqlite").exists():
                    raise ValueError(f"Incomplete local checkpoint. Resume on fresh scratch: {folder}")
                if session is None:
                    session = cli._open_session(local, center, size, stream_contacts=True)
                _checkpointed(local, center, size, search, None, session=session, staged=chunk)
            if previous is not None:
                writer.writerows(previous.result())
                previous = None
            if dock:
                previous = publisher.submit(_archive, folder, names, target, token, library)
            else:
                writer.writerows(chunk)
            if not args.quiet:
                cli._log(f"{'Docked' if dock else 'Recovered'} "
                         f"{min(start + n, total)}/{total} ligands")
        if previous is not None:
            writer.writerows(previous.result())


def screen(args, center, size, search):
    """Publish the combined score file last. Retain local checkpoints on failure."""
    args.scratch_chunk_size = args.scratch_chunk_size or 10000
    root = args.local_scratch.resolve()
    output = args.out_dir
    if (root == output.resolve() or output.resolve() in root.parents
            or args.ligand_dir.resolve() in (root, output.resolve())):
        raise ValueError("Use separate scratch, ligand and output locations")
    cli._check_checkpoint_folder(output.parent)
    cli._check_checkpoint_folder(root)
    state = output / ".shoal"
    summary = output / "scores.csv"
    try:
        with ExitStack() as stack:
            library = Library(args, stack)
            root.mkdir(parents=True, exist_ok=True)
            if args.resume:
                if not _check_path(output, directory=True) or not _check_path(state, directory=True):
                    raise ValueError("--resume needs an existing --local-scratch run in --out-dir")
            else:
                output.mkdir(parents=True)
                state.mkdir()
            stack.enter_context(_locked(state / "lock"))
            token = _identity(args, search, library, state / "scratch.json")
            work = _workspace(root, token)
            if not args.quiet:
                cli._log(f"Local checkpoints: {work}. Shared archives: {output}")
            with _temporary(work / "scores.csv", mode="w", encoding="utf-8", newline="") as tmp:
                writer = csv.writer(tmp)
                writer.writerow(cli._SCORE_COLUMNS)
                _pipeline(args, center, size, search, library, token, work, writer)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp.close()
                if _check_path(summary):
                    if not args.resume or _digest(summary) != _digest(tmp.name):
                        raise ValueError(f"Existing score summary changed: {summary}")
                else:
                    _publish(Path(tmp.name), summary)
            shutil.rmtree(work)
    except (KeyError, sqlite3.Error, zipfile.BadZipFile, zipfile.LargeZipFile,
            EOFError, csv.Error, zlib.error) as exc:
        raise ValueError(f"Invalid scratch input or result archive: {exc}") from exc
    return 0