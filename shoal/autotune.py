"""Measure the batch settings of an explicitly requested ligand-screen pilot.

Example for the checkpointed search (enter as one command)

    shoal autotune --throughput --backend cuda --warp-reduce --starts 512 --steps 60
        --num-modes 1 --receptor examples/1iep/receptor.pdbqt --config examples/1iep/box.txt
        --ligand-dir ligands --sample-size 2048 --report throughput-tuning.json

This tests counts 1 through 20 when the sample can fill every stream at a given batch cap.
Each trial starts fresh, including the first successful layout used for verification.
The three fastest successful layouts run again in reverse rank order, then in
forward order. The lowest median wall time across all three trials wins.
"""

from argparse import BooleanOptionalAction, Namespace
from contextlib import contextmanager, nullcontext
import csv
from functools import partial
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
from random import Random
from shutil import rmtree
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import pyopencl as cl

from . import _MAX_STREAMS, __version__, cli
from .cli import _SCORE_COLUMNS, _dispatch, _ligand_paths, _log, _worker_shards
from .engine import _device
from .output import open_output


_CONTROL = (1, 64, 0)  # workers, batch, streams
_STREAM_BATCHES = (16, 32, 64)
_WORKER_BATCHES = (8, 16, 32)
_WORKER_COUNTS = (1, 4, 7, 10, 12)


def add_options(parser):
    """Add calibration options to the opt-in CLI parser."""
    group = parser.add_argument_group("Batch calibration")
    group.add_argument("--sample-size", type=int,
                       help="maximum ligands sampled per trial (default: 2048 for streams, 1024 otherwise)")
    group.add_argument("--tune-streams", action=BooleanOptionalAction,
                       help="require CUDA stream tuning or disable it (default: automatic for eligible "
                            "CUDA screens with --num-modes 1 and the native host library. "
                            "Standard streams also require --warp-reduce.)")
    group.add_argument("--stream-counts", type=int, metavar="N", nargs="+", choices=range(1, _MAX_STREAMS + 1),
                       help=f"require stream tuning and choose counts to test (default: 1–{_MAX_STREAMS})")
    group.add_argument("--worker-counts", type=int, nargs="+",
                       help="also compare these conventional process counts during stream tuning, "
                            "or set the worker grid for other screens (default there: 1 4 7 10 12). "
                            "Unavailable with --throughput")
    group.add_argument("--batch-sizes", type=int, nargs="+",
                       help="ligands per batch (default: 16 32 64 for streams, 8 16 32 otherwise)")
    group.add_argument("--report", type=Path, help="optional path for a new JSON tuning report")
    parser.set_defaults(auto_stage=False, overwrite=False, quiet=True)


def _trial_args(args, workers, batch, streams=0):
    """Give validation and dispatch the same production scheduling options."""
    return Namespace(**(vars(args) | {"workers": workers, "batch": batch, "streams": streams}))


def _label(workers, batch, streams=None):
    """Include the stream count only for an opt-in sweep."""
    label = f"workers {workers}, batch {batch}"
    return label if streams is None else f"{label}, streams {streams}"


@contextmanager
def _trial_directory(workspace):
    """Start fresh, reusing absolute paths only for byte comparisons with the standard control."""
    if workspace is None:
        with TemporaryDirectory(prefix="shoal-tune-") as folder:
            yield Path(folder)
        return
    folder = Path(workspace) / "trial"
    folder.mkdir()
    try:
        yield folder
    finally:
        if folder.exists():  # The first successful run becomes the reference.
            rmtree(folder)


def _save_control(folder, reference):
    """Allow a brief Windows sharing lock to clear after closing the control files."""
    for wait in (0.01, 0.02, 0.04, 0.08, 0.16):
        try:
            folder.rename(reference)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32):
                raise
            sleep(wait)
    # A persistent failure must stop tuning before any comparisons are made.
    folder.rename(reference)


def _verify_outputs(summary, jobs, setting):
    """Keep the complete control on disk and compare every measured output to it."""
    reference = summary.parent.with_name("reference")
    if not summary.is_file() or not all(path.is_file() for _, path in jobs):
        raise ValueError(f"{_label(*setting)}: missing score CSV or pose")
    if setting == _CONTROL and not reference.exists():
        with summary.open(encoding="utf-8", newline="") as stream:
            rows = csv.reader(stream)
            if tuple(next(rows, ())) != _SCORE_COLUMNS:
                raise ValueError("Invalid control score header")
            for (ligand, pose), row in zip(jobs, rows, strict=True):
                source, score, path, status, error, cnn = row
                if ((source, path, status, error, cnn) != (str(ligand), str(pose), "ok", "", "")
                        or not score or not isfinite(float(score)) or not pose.stat().st_size):
                    raise ValueError(f"Incomplete control output for {ligand}")
        _save_control(summary.parent, reference)
        return
    if summary.read_bytes() != (reference / summary.name).read_bytes():
        raise ValueError(f"Score CSV differs from the conventional control for {_label(*setting)}")
    for ligand, pose in jobs:
        if pose.read_bytes() != (reference / pose.name).read_bytes():
            raise ValueError(f"Pose for {ligand} differs from the conventional control for {_label(*setting)}")


def _verify_throughput(summary, jobs, reference):
    """Compare scores and pose digests in input order, allowing writer directories to vary.

    Keep only a digest per pose so the first successful trial's checkpoint can be
    discarded before the next trial. The ordered CSV must account for every pose.
    """
    folder = summary.parent
    files = set(folder.rglob("*.pdbqt"))
    if not summary.is_file() or len(files) != len(jobs):
        raise ValueError("Expected scores.csv and one throughput pose per sampled ligand")
    root = folder.resolve()
    first = not reference
    with summary.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if tuple(next(rows, ())) != _SCORE_COLUMNS:
            raise ValueError("Invalid throughput score header")
        for (ligand, expected), row in zip(jobs, rows, strict=True):
            source, value, path, status, error, cnn = row
            score = float(value)
            pose = folder / path
            if ((source, status, error, cnn) != (str(ligand), "ok", "", "")
                    or not isfinite(score)):
                raise ValueError(f"Incomplete throughput score for {ligand}")
            if (pose.name != expected.name or pose not in files or not pose.is_file()
                    or not pose.resolve().is_relative_to(root) or not pose.stat().st_size):
                raise ValueError(f"Invalid throughput pose for {ligand}")
            files.remove(pose)
            result = score, sha256(pose.read_bytes()).digest()
            if first:
                reference[ligand] = result
            elif reference.get(ligand) != result:
                raise ValueError(f"Score or pose for {ligand} differs from the throughput reference")


def _trial(args, center, size, ligands, search, num_modes, gnina, workers, batch, streams=0, *,
           workspace=None, reference=None):
    """Time worker setup, docking and pose output with a disposable output directory."""
    trial_args = _trial_args(args, workers, batch, streams)
    label = _label(workers, batch, streams if args.tune_streams else None)
    with _trial_directory(workspace) as folder:
        if args.throughput:
            trial_args.out_dir = folder
            trial_args.resume = False
            summary = folder / "scores.csv"
            jobs = [(ligand, folder / f"{ligand.stem}_out.pdbqt") for ligand in ligands]
        else:
            summary = folder / "scores.csv" if workspace is not None else None
            jobs = [(ligand, folder / f"{index}.pdbqt") for index, ligand in enumerate(ligands)]
        shards = _worker_shards(jobs, workers, batch)
        start = perf_counter()
        try:
            status = _dispatch(trial_args, center, size, shards, search, num_modes, gnina, summary)
        except (OSError, ValueError, RuntimeError, cl.Error) as exc:
            _log(f"{label}: {exc}", error=True)
            return None
        elapsed = perf_counter() - start
        if status == 130:
            raise KeyboardInterrupt
        if status or (summary is None and not all(path.is_file() for _, path in jobs)):
            _log(f"{label}: incomplete trial", error=True)
            return None
        if args.throughput:
            # Warm-up uses a smaller sample and never establishes the measured reference.
            try:
                _verify_throughput(summary, jobs, {} if reference is None else reference)
            except (ValueError, csv.Error) as exc:
                raise ValueError(f"{label}: {exc}") from exc
        elif summary is not None:
            _verify_outputs(summary, jobs, (workers, batch, streams))
    return elapsed


def _report(args, search, gpu, sample_size, winner, measurements):
    """Write search settings and trial timings for reuse on equivalent batch workers."""
    def settings(key):
        """Keep the original JSON schema for conventional pilots."""
        return dict(zip(("workers", "batch", "streams"), key))

    report = {
        "shoal_version": __version__,
        "backend": args.backend,
        "gpu": gpu.name,
        "driver": gpu.driver_version,
        "sample_size": sample_size,
        "search": {
            "starts": search.starts, "steps": search.steps, "rounds": search.rounds,
            "finalists": search.finalists, "refine_steps": search.refine_steps,
            "staged": search.staged, "scoring": args.scoring, "num_modes": args.num_modes,
            "warp_reduce": args.warp_reduce,
        },
        "recommendation": {
            **settings(winner),
            "ligands_per_second": sample_size / median(measurements[winner]),
        },
        "trials": [
            {**settings(key), "wall_seconds": times}
            for key, times in measurements.items()
        ],
    }
    if args.tune_streams:
        successful = sum(t is not None for times in measurements.values() for t in times)
        # The standard sweep always starts with a mandatory conventional control.
        reference = next(key for key, times in measurements.items() if times[0] is not None)
        report["verification"] = {
            "reference": settings(reference), "compared_trials": successful - 1,
            "score_csv": "exact scores by ligand" if args.throughput else "byte-identical",
            "poses_per_trial": sample_size, "pose_files": "byte-identical",
        }
    if args.backend == "cuda":
        report["search"]["throughput"] = args.throughput
    with open_output(args.report, overwrite=False) as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def _select_search(args, count):
    """Only switch searches when the requested grid can run a throughput trial."""
    if (args.throughput or args.standard or args.backend != "cuda"
            or args.tune_streams is False or args.worker_counts):
        return
    batches = args.batch_sizes or _STREAM_BATCHES
    streams = min(args.stream_counts or (1,))
    if any(not 2 <= cap <= 64 for cap in batches) or min(batches) * streams > count:
        return
    trial = _trial_args(args, 1, min(batches), streams)
    selected = cli._auto_throughput(trial, tuning=True)
    if selected is not None:
        args.throughput = True
        args.warp_reduce = selected.warp_reduce


def _use_streams(args, count):
    """Share the docking preflight. Only automatic selection can fall back to workers."""
    if args.throughput and (args.tune_streams is False or args.worker_counts):
        raise ValueError("--throughput tunes CUDA streams only. Omit --no-tune-streams and --worker-counts")
    if args.tune_streams is False and args.stream_counts:
        raise ValueError("--stream-counts conflicts with --no-tune-streams")
    required = args.throughput or args.tune_streams or args.stream_counts
    if args.tune_streams is False or (not required and args.backend != "cuda"):
        return False
    if args.backend != "cuda":
        raise ValueError("Stream tuning requires --backend cuda")
    try:
        cli._stream_requirements(_trial_args(args, 1, _CONTROL[1], 1))
        if not args.throughput and count < _CONTROL[1]:
            raise ValueError("--tune-streams needs at least 64 distinct ligands to fill the control batch")
        if any(not 2 <= cap <= 64 for cap in args.batch_sizes or ()):
            raise ValueError("Stream tuning needs --batch-sizes between 2 and 64")
    except ValueError as exc:
        if required:
            raise
        _log(f"Tuning conventional workers instead of streams. {exc}")
        return False
    return True


def _candidates(args, count):
    """Only measure layouts with enough ligands to fill each worker or stream once."""
    if not args.tune_streams and not args.throughput:
        workers = sorted(set(args.worker_counts or _WORKER_COUNTS))
        batches = sorted(set(args.batch_sizes or _WORKER_BATCHES))
        return [(n, cap) for n, cap in product(workers, batches) if n * cap <= count]

    batches = sorted(set(args.batch_sizes or _STREAM_BATCHES))
    streams = sorted(set(args.stream_counts or range(1, _MAX_STREAMS + 1)))
    candidates = [(1, cap, n) for cap, n in product(batches, streams) if cap * n <= count]
    if not candidates:
        raise ValueError("Increase --sample-size or reduce the stream count or batch size to fill every stream")
    if len(candidates) < len(batches) * len(streams):
        _log(f"Skipping layouts too large for this sample. Use at least {max(batches) * max(streams)} "
             "distinct ligands to fill the entire stream grid.")
    if args.throughput:
        return candidates
    for n, cap in product(sorted(set(args.worker_counts or ())), batches):
        if n * cap <= count and (n, cap, 0) != _CONTROL:
            candidates.append((n, cap, 0))
    return candidates


def tune(args, center, size, search, num_modes, gnina):
    """Confirm the three fastest throughput layouts or the two fastest standard layouts."""
    grids = (args.worker_counts or (), args.batch_sizes or ())
    if (args.sample_size is not None and args.sample_size < 2) or any(value < 1 for grid in grids for value in grid):
        raise ValueError("Use at least two sampled ligands and positive worker counts and batch sizes")
    if args.report:
        cli._check_checkpoint_folder(args.report.parent)
    if args.report and (args.report.exists() or args.report.is_symlink()):
        raise ValueError(f"Tuning report already exists: {args.report}")
    if args.report and not args.report.parent.is_dir():
        raise ValueError(f"Tuning report directory does not exist: {args.report.parent}")

    ligands = _ligand_paths(args)
    count = min(args.sample_size or 2048, len(ligands))
    requested_throughput = args.throughput
    _select_search(args, count)
    args.tune_streams = _use_streams(args, count)
    if not args.tune_streams and args.sample_size is None:
        count = min(1024, count)
    candidates = _candidates(args, count)
    if count < 2 or not candidates:
        raise ValueError("Supply a sample large enough for the candidates, or use smaller worker counts and batches")
    rng = Random(args.seed)
    sample = [ligands[index] for index in sorted(rng.sample(range(len(ligands)), count))]
    if len({ligand.resolve() for ligand in sample}) != count:
        raise ValueError("Use distinct ligand files in the tuning sample")
    for ligand in sample:
        if not ligand.is_file():
            raise ValueError(f"Input file does not exist or is not a file: {ligand}")

    cli._announce_search(args, requested_throughput=requested_throughput)
    gpu = _device(args.device, args.backend)
    _log(f"Tuning {gpu.name} ({args.backend}) with {count} ligands, "
         f"{search.starts} starts, {search.steps} steps")
    if args.throughput:
        _log("Checking throughput scores and pose bytes against the first successful CUDA stream layout.")
    elif args.tune_streams:
        _log("Checking CUDA streams in one process against a conventional one-worker reference. "
             "Each successful trial must match its scores and poses byte for byte.")
    # Warm only the execution paths measured by this search.
    warmup = sample[:8]
    if args.throughput:
        warm_layouts = [candidates[0]]
    else:
        warm_streams = (0, 1) if args.tune_streams else (0,)
        warm_layouts = [(1, len(warmup), n) for n in warm_streams]
    for layout in warm_layouts:
        if _trial(args, center, size, warmup, search, num_modes, gnina, *layout) is None:
            raise ValueError("Calibration warm-up failed. Check the input files and GPU output above")

    # Start with the smallest requested layout that fits, without measuring it twice.
    first = candidates.pop(0) if args.throughput else _CONTROL
    rng.shuffle(candidates)
    if args.tune_streams:
        candidates.insert(0, first)
    check = TemporaryDirectory(prefix="shoal-check-") if args.tune_streams and not args.throughput else nullcontext()
    with check as workspace:
        trial = partial(_trial, args, center, size, sample, search, num_modes, gnina,
                        workspace=workspace, reference={} if args.throughput else None)
        winner, measurements = _sweep(candidates, trial, count, throughput=args.throughput)

    rate = count / median(measurements[winner])
    flags = f"--workers {winner[0]} --batch {winner[1]}"
    if args.tune_streams:
        flags += f" --streams {winner[2]} --backend cuda --warp-reduce"
        flags += f" --starts {search.starts} --steps {search.steps} --num-modes {num_modes}"
    if args.backend == "cuda":
        flags += " --throughput" if args.throughput else " --standard"
    _log(f"Recommended: {flags} ({rate:.2f} ligands/s, median of 3 trials)")
    if args.report:
        _report(args, search, gpu, count, winner, measurements)
    return 0


def _sweep(candidates, trial, count, *, throughput=False):
    """Retest finalists in reverse and forward order and rank complete triples by median."""
    def rank(key, seconds):
        """Preserve pilot order for throughput ties and layout order for standard ties."""
        return seconds if throughput else (seconds, key)

    measurements = {}
    for key in candidates:
        elapsed = trial(*key)
        measurements[key] = [elapsed]
        if key == _CONTROL and elapsed is None:
            raise ValueError("The conventional control failed. Cannot verify stream outputs")
        if elapsed is not None:
            _log(f"{_label(*key)}: {count / elapsed:.2f} ligands/s")

    if _CONTROL in measurements and not any(
        key[2] and times[0] is not None for key, times in measurements.items()
    ):
        raise ValueError("All CUDA stream trials failed. Check the optional native build and GPU output")

    successful = sorted((key for key in measurements if measurements[key][0] is not None),
                        key=lambda key: rank(key, measurements[key][0]))
    if not successful:
        raise ValueError("All tuning trials failed. Check the GPU output and try smaller batches or fewer workers")

    finalists = successful[:3 if throughput else 2]
    for order in (finalists[::-1], finalists):
        for key in order:
            times = measurements[key]
            # Finish both throughput passes even if a reverse-order retest failed.
            if throughput or None not in times:
                times.append(trial(*key))
    confirmed = [key for key in finalists if None not in measurements[key]]
    if not confirmed:
        raise ValueError("The fastest configurations failed on repeat. Try smaller batches or fewer workers")

    winner = min(confirmed, key=lambda key: rank(key, median(measurements[key])))
    return winner, measurements
