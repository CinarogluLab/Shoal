"""Bounded I/O for CUDA streams and OpenCL queues. GPU work stays on the main thread."""

from collections import defaultdict, deque
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv

from . import cli, _prefetch
from .output import open_output
from .structure import host_available, host_save_many, host_window, read_ligand


def check_host():
    """Give actionable errors before creating a destination or allocating GPU buffers."""
    if not host_available():
        raise ValueError(
            "CUDA streaming needs Windows or Linux x86-64 and the optional native library. "
            "Build it with python scripts/build_cuda_host.py or omit --streams."
        )


def _write_block(block, overwrite, quiet):
    """Create distinct output files and preserve individual failures for the ordered CSV."""
    statuses = [0] * len(block) if overwrite else host_save_many(block)
    records = {}
    lines = []
    for status, (source, path, result) in zip(statuses, block, strict=True):
        try:
            if status < 0:
                raise OSError("Could not create or finish the pose file")
            if not status:
                result.write(path, overwrite=overwrite)
        except (OSError, ValueError, RuntimeError) as exc:
            records[path] = ("", "write_error", str(exc), "")
            cli._log(f"{path}: {exc}", error=True)
            continue
        best = result.poses[0]
        records[path] = (best.affinity, "ok", "", best.cnn_score)
        if not quiet:
            timing = result.seconds
            per = timing["total"] / timing.get("jobs", 1)
            lines.append(
                f"{os.path.basename(source)}  {best.affinity:.2f} kcal/mol  "
                f"{per * 1000:.1f} ms  (maps {timing['maps'] * 1000:.1f} ms)  {path}"
            )
    if lines:
        cli._log("\n".join(lines))
    return records


def _read_window(jobs):
    """Parse ahead while the GPU works, including on hosts without a native parser."""
    items = host_window(jobs)
    for i, item in enumerate(items):
        if item is None:
            try:
                items[i] = read_ligand(jobs[i][0])
            except (OSError, ValueError) as exc:
                items[i] = exc
    return items


def _prepare(session, chunk, native, outcomes):
    """Report individual input failures and group prepared ligands by kernel shape."""
    prepared = []
    for (source, path), item in zip(chunk, native, strict=True):
        try:
            if isinstance(item, Exception):
                raise item
            ligand = item if item is not None else session.prepare_ligand(source)
            prepared.append((ligand, source, path))
        except (OSError, ValueError) as exc:
            outcomes[path] = ("", "input_error", str(exc), "")
            cli._log(f"{source}: {exc}", error=True)
    prepared.sort(key=lambda item: session._shape_for(len(item[0].coords), len(item[0].axes)))
    return prepared


def _groups(session, jobs, reader, first, outcomes, cap, *, load=None):
    """Prefetch two windows and carry the tail of each shape into the next."""
    # Pack only eligible CUDA inputs together. A single unscored torsion
    # pivot or a 33rd scoring atom would otherwise demote its whole batch.
    compact = getattr(session, "_stream_contacts", None) is not None
    if compact:
        from ._cuda_pipeline import _compact_group

    load = load or _read_window
    pending = deque([first])
    buckets = defaultdict(list)
    ahead = 512
    for i in range(0, len(jobs), 512):
        while len(pending) < 3 and ahead < len(jobs):
            pending.append(reader.submit(load, jobs[ahead : ahead + 512]))
            ahead += 512
        window = _prepare(session, jobs[i : i + 512], pending.popleft().result(), outcomes)
        for item in window:
            ligand = item[0]
            shape = session._shape_for(len(ligand.coords), len(ligand.axes))
            if compact and shape in ((48, 8), (48, 12)) and _compact_group((ligand,)):
                shape = (40, 12)
            group = buckets[shape]
            group.append(item)
            if len(group) == cap:
                yield group[:]
                group.clear()
    for group in buckets.values():
        if group:
            yield group


def _stream_name(args):
    """Use the scheduler terminology of the selected backend."""
    return "OpenCL queue(s)" if args.backend == "opencl" else "CUDA stream(s)"


def _stream_jobs(args, session, groups, search):
    """Select a backend without importing CUDA bindings for an OpenCL screen."""
    if args.backend == "opencl":
        from ._opencl_pipeline import stream_jobs
    else:
        from ._cuda_pipeline import stream_jobs

    options = {"throughput": True} if getattr(args, "throughput", False) else {}
    return stream_jobs(session, groups, search, args.seed, args.batch, args.streams, **options)


def _run(session, groups, args, search, outcomes, quiet):
    """Drain all writers on exit and propagate worker exceptions to the caller."""
    pending = deque()
    results = _stream_jobs(args, session, groups, search)
    with ThreadPoolExecutor(max_workers=6) as writers, closing(results):
        for group, docked in results:
            block = [
                (source, path, result) for (_, source, path), result in zip(group, docked, strict=True)
            ]
            for i in range(0, len(block), 16):
                if len(pending) >= 24:
                    outcomes.update(pending.popleft().result())
                pending.append(writers.submit(_write_block, block[i : i + 16], args.overwrite, quiet))
        for future in pending:
            outcomes.update(future.result())


def _save_ready(queue, results):
    """Share one durable commit across returns already waiting for disk I/O.

    Never wait for a batch to fill. Each GPU return keeps its own SQLite row.
    A sentinel follows the last return, even when the GPU iterator raises.
    """
    from queue import Empty

    while (first := queue.get()) is not None:
        ready = [first]
        while len(ready) < 4:
            try:
                batch = queue.get_nowait()
            except Empty:
                break
            if batch is None:
                results.save_many(ready)
                return
            ready.append(batch)
        results.save_many(ready)


def _commit_groups(session, groups, args, search, results):
    """Keep one writer and bound both queued and uncommitted GPU returns."""
    from queue import Full, Queue

    runs = _stream_jobs(args, session, groups, search)
    queue = Queue(maxsize=4)
    with closing(runs), ThreadPoolExecutor(max_workers=1) as commits:
        writer = commits.submit(_save_ready, queue, results)

        def enqueue(batch):
            """Surface a failed write even when the producer is blocked on a full queue."""
            while not writer.done():
                try:
                    queue.put(batch, timeout=0.05)
                    return
                except Full:
                    continue
            writer.result()

        try:
            for batch in runs:
                enqueue(batch)
        finally:
            enqueue(None)
            writer.result()


def _trial_jobs(args, planned):
    """Use the tuner's fixed sample and fresh disposable directory, never the whole library."""
    jobs, summary = planned
    out = args.out_dir
    if (not getattr(args, "tune_streams", False) or args.resume or not jobs
            or summary != out / "scores.csv" or not out.is_dir() or any(out.iterdir())):
        raise ValueError("A throughput trial needs a fresh tuning directory and default scores.csv")
    if (len({path for _, path in jobs}) != len(jobs)
            or any(path != out / f"{source.stem}_out.pdbqt" for source, path in jobs)):
        raise ValueError("Expected distinct throughput pose paths in the tuning directory")
    return [(os.fspath(source), os.fspath(path)) for source, path in jobs]


def _checkpointed(args, center, size, search, planned, *, session=None, staged=None):
    """Recover the full ordered index before submitting only uncommitted ligands."""
    from ._durable import Results

    with ThreadPoolExecutor(max_workers=2) as reader:
        first = None

        def prefetch(sources):
            """Overlap the fresh run's first window with checkpoint and GPU setup."""
            nonlocal first
            first = reader.submit(_prefetch.consume, sources, _read_window)

        load = _read_window if staged is None else staged.load
        if staged is not None:
            jobs = staged.jobs
        elif planned is None:
            jobs, _ = _plan(args, prefetch)
        else:
            jobs = _trial_jobs(args, planned)
        with Results(args, jobs, search, "parts", 10, 16, packed=staged) as results:
            pending = jobs
            if args.resume:
                pending = [job for job in jobs if job[0] not in results.records]
            if pending:
                if first is None:
                    first = reader.submit(load, pending[:512])
                if not getattr(args, "quiet", False):
                    cli._log(f"Docking {len(pending)} of {len(jobs)} ligand(s) with --throughput, "
                             f"{args.streams} {_stream_name(args)}, batch {args.batch}, "
                             f"{search.starts} starts, {search.steps} steps")
                packed = args.backend == "cuda" and "SHOAL_CUDA_POSES_PER_BLOCK" not in os.environ
                if session is None:
                    session = cli._open_session(args, center, size, stream_contacts=packed)
                session.prepare_maps()
                errors = {}
                groups = _groups(session, pending, reader, first, errors, args.batch, load=load)
                _commit_groups(session, groups, args, search, results)
                if errors:
                    raise RuntimeError(f"Could not prepare {len(errors)} ligand(s). "
                                       "Committed poses remain available for --resume")
            results.finish()
    return 0


def screen(args, center, size, search, *, planned=None):
    """Overlap startup, file checks and parsing; publish one input-ordered score report."""
    if getattr(args, "throughput", False):
        return _checkpointed(args, center, size, search, planned)
    quiet = getattr(args, "quiet", False)
    outcomes = {}
    with ThreadPoolExecutor(max_workers=2) as reader:
        first = None

        def prefetch(sources):
            """Begin parsing while the planner checks for destination collisions."""
            nonlocal first
            first = reader.submit(_prefetch.consume, sources, _read_window)

        if planned is None:
            plan = reader.submit(_plan, args, prefetch)
        else:
            jobs, summary = planned
            first = reader.submit(_read_window, jobs[:512])
        packed = (args.backend == "cuda" and (search.starts, search.steps) == (512, 60)
                  and "SHOAL_CUDA_POSES_PER_BLOCK" not in os.environ)
        session = cli._open_session(args, center, size, stream_contacts=packed)
        session.prepare_maps()
        if planned is None:
            jobs, summary = plan.result()
        if not quiet:
            cli._log(
                f"Docking {len(jobs)} ligand(s) with 1 worker, {args.streams} {_stream_name(args)}, "
                f"batch {args.batch}, {search.starts} starts, {search.steps} steps, Vina scoring"
            )
        groups = _groups(session, jobs, reader, first, outcomes, args.batch)
        _run(session, groups, args, search, outcomes, quiet)

    if len(outcomes) != len(jobs):
        raise RuntimeError("Missing stream results")
    successes = sum(record[1] == "ok" for record in outcomes.values())
    if summary is not None:
        with open_output(summary, overwrite=args.overwrite, newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(cli._SCORE_COLUMNS)
            writer.writerows(
                (source, *outcomes[path][:1], path, *outcomes[path][1:]) for source, path in jobs
            )
        if not quiet:
            cli._log(f"Saved results for {successes} of {len(jobs)} ligands. Score summary: {summary}")
    return int(successes != len(jobs))


def _plan(args, prefetch):
    """Fast case for a flat ligand directory and a fresh unambiguous output tree."""
    from pathlib import Path
    from .ligand_index import _ordered_names
    import re

    directory = args.ligand_dir
    out = args.out_dir

    def fallback():
        """Use the full planner only for screens that do not require checkpointing."""
        if getattr(args, "throughput", False):
            raise ValueError("--throughput needs one flat, nonempty --ligand-dir with unambiguous "
                             "PDBQT names and a separate --out-dir")
        return cli._plan_outputs(args, None, prefetch)

    if (
        not directory
        or not out
        or args.ligand_index
        or args.ligand
        or args.out is not None
        or args.summary is not None
        or args.flex
        or args.maps
    ):
        return fallback()
    for path in (args.receptor, args.config):
        if path is not None and not path.is_file():
            if getattr(args, "throughput", False):
                raise ValueError(f"Missing --throughput input file: {path}")
            return fallback()
    if directory.resolve() == out.resolve() or not directory.is_dir():
        return fallback()
    with os.scandir(directory) as it:
        names = [
            item.name
            for item in it
            if os.path.normcase(item.name).endswith(".pdbqt") and item.is_file()
        ]
    if not names:
        return fallback()
    if getattr(args, "throughput", False):
        # The checkpoint derives every output from a directory entry in a private
        # tree. Preserve spaces, non-ASCII names and dots from the prepared index.
        if any(len(name) == 6 for name in names):
            raise ValueError("--throughput requires a ligand name before .pdbqt")
    else:
        safe = re.compile(r"[A-Za-z0-9_-]+[.][pP][dD][bB][qQ][tT]").fullmatch
        if not all(map(safe, names)):
            return fallback()
    if len(set(map(os.path.normcase, names))) != len(names):
        return fallback()
    if os.name == "nt" and any(Path(n).is_reserved() for n in names):
        return fallback()
    names = _ordered_names(directory, names)
    prefix = os.path.join(str(directory), "")
    target = os.path.join(str(out), "")
    if getattr(args, "resume", False):
        if not (out / ".shoal" / "results.sqlite").is_file():
            raise ValueError("--resume requires an existing checkpoint in --out-dir")
        # The first pending window is unknown until Results has verified the journal.
    else:
        try:
            out.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            if getattr(args, "throughput", False):
                raise ValueError("Use a fresh --out-dir for --throughput or --resume an existing run") from None
            return fallback()
        prefetch([prefix + n for n in names[:512]])
    jobs = [(prefix + n, target + n[:-6] + "_out.pdbqt") for n in names]
    return jobs, out / "scores.csv"
