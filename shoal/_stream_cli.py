"""Bounded I/O for the opt-in CUDA library pipeline. CUDA stays on the main thread."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv

from . import cli
from .output import open_output
from .structure import host_available, host_save_many, host_window


def check_host():
    """Give actionable errors before creating a destination or allocating GPU buffers."""
    if not host_available():
        raise ValueError("CUDA streaming needs Windows or Linux x86-64 and the optional native library. "
                         "Build it with python scripts/build_cuda_host.py or omit --streams.")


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
            lines.append(f"{source.name}  {best.affinity:.2f} kcal/mol  "
                         f"{per * 1000:.1f} ms  (maps {timing['maps'] * 1000:.1f} ms)  {path}")
    if lines:
        cli._log("\n".join(lines))
    return records


def _prepare(session, chunk, native, outcomes):
    """Use the standard parser for inputs outside the small native layout."""
    prepared = defaultdict(list)
    for (source, path), item in zip(chunk, native, strict=True):
        try:
            ligand = item if item is not None else session.prepare_ligand(source)
            shape = session._shape_for(len(ligand.coords), len(ligand.axes))
            prepared[shape].append((ligand, source, path))
        except (OSError, ValueError) as exc:
            outcomes[path] = ("", "input_error", str(exc), "")
            cli._log(f"{source}: {exc}", error=True)
    return prepared


def _groups(session, jobs, reader, first, outcomes, cap):
    """Read one window ahead. Sorting changes execution order only within a window."""
    for i in range(0, len(jobs), 512):
        chunk = jobs[i:i + 512]
        native = first.result()
        if i + 512 < len(jobs):
            first = reader.submit(host_window, jobs[i + 512:i + 1024])
        window = _prepare(session, chunk, native, outcomes)
        # Keep a short tail in its own shape. A single larger ligand would
        # otherwise force every pose in the tail to use a larger kernel.
        for shape in sorted(window):
            bucket = window[shape]
            for j in range(0, len(bucket), cap):
                yield bucket[j:j + cap]


def _run(session, groups, args, search, outcomes, quiet):
    """Drain all writers on exit and propagate worker exceptions to the caller."""
    from ._cuda_pipeline import stream_jobs

    pending = deque()
    results = stream_jobs(session, groups, search, args.seed, args.batch, args.streams)
    with ThreadPoolExecutor(max_workers=4) as writers, closing(results):
        for group, docked in results:
            block = [(source, path, result)
                     for (_, source, path), result in zip(group, docked, strict=True)]
            for i in range(0, len(block), 16):
                if len(pending) >= 24:
                    outcomes.update(pending.popleft().result())
                pending.append(writers.submit(_write_block, block[i:i + 16], args.overwrite, quiet))
        for future in pending:
            outcomes.update(future.result())


def screen(args, center, size, search, *, planned=None):
    """Overlap startup, file checks and parsing; publish one input-ordered score report."""
    quiet = getattr(args, "quiet", False)
    outcomes = {}
    with ThreadPoolExecutor(max_workers=2) as reader:
        first = None

        def prefetch(sources):
            """Begin parsing while the planner checks for destination collisions."""
            nonlocal first
            first = reader.submit(host_window, [(path, None) for path in sources])

        if planned is None:
            plan = reader.submit(cli._plan_outputs, args, None, prefetch)
        else:
            jobs, summary = planned
            first = reader.submit(host_window, jobs[:512])
        session = cli._open_session(args, center, size)
        session.prepare_maps()
        if planned is None:
            jobs, summary = plan.result()
        if not quiet:
            cli._log(f"Docking {len(jobs)} ligand(s) with 1 worker, {args.streams} CUDA stream(s), "
                     f"batch {args.batch}, {search.starts} starts, {search.steps} steps, Vina scoring")
        groups = _groups(session, jobs, reader, first, outcomes, args.batch)
        _run(session, groups, args, search, outcomes, quiet)

    if len(outcomes) != len(jobs):
        raise RuntimeError("Missing CUDA stream results")
    successes = sum(record[1] == "ok" for record in outcomes.values())
    if summary is not None:
        with open_output(summary, overwrite=args.overwrite, newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(cli._SCORE_COLUMNS)
            writer.writerows((source, *outcomes[path][:1], path, *outcomes[path][1:])
                             for source, path in jobs)
        if not quiet:
            cli._log(f"Saved results for {successes} of {len(jobs)} ligands. Score summary: {summary}")
    return int(successes != len(jobs))
