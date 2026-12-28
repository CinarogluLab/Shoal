"""Compare two local Shoal checkouts on identical CUDA stream jobs."""

import argparse
import csv
import hashlib
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def trial(checkout, command, output, count):
    """Time a fresh interpreter, then verify every output outside the timer."""
    start = perf_counter()
    subprocess.run(command, cwd=checkout, check=True, stdout=subprocess.DEVNULL)
    seconds = perf_counter() - start
    with (output / "scores.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != count or any(row["status"] != "ok" for row in rows):
        raise RuntimeError(f"Incomplete screen in {checkout}")
    files = {p.name: hashlib.sha256(p.read_bytes()).digest() for p in output.iterdir()}
    if len(files) != count + 1:
        raise RuntimeError(f"Expected {count} poses and one CSV in {output}")
    # Reuse the exact destination path because it appears in the score CSV.
    shutil.rmtree(output)
    return seconds, files


def main():
    """Alternate two versions after warming their compilation caches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="other Shoal source root")
    parser.add_argument("--receptor", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ligand-index", type=Path, required=True,
                        help="text file with one absolute PDBQT path per line")
    parser.add_argument("--scoring", default="vina")
    parser.add_argument("--starts", type=int, default=512)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    roots = [args.baseline.resolve(), Path(__file__).resolve().parents[1]]
    if any(not (root / "shoal/__main__.py").is_file() for root in roots):
        parser.error("both source roots must contain shoal/__main__.py")
    if args.repeats < 1 or args.streams < 1:
        parser.error("repeats and streams must be positive")
    index = args.ligand_index.resolve()
    paths = [Path(line) for line in index.read_text(encoding="utf-8-sig").splitlines() if line]
    if not paths or not all(path.is_absolute() for path in paths):
        parser.error("provide a nonempty index of absolute ligand paths")
    count = len(paths)
    with TemporaryDirectory(prefix="shoal-paired-") as work:
        output = Path(work) / "out"
        command = [
            sys.executable, "-m", "shoal", "--backend", "cuda", "--warp-reduce",
            "--receptor", str(args.receptor.resolve()), "--config", str(args.config.resolve()),
            "--ligand-index", str(index), "--scoring", args.scoring, "--starts", str(args.starts),
            "--steps", str(args.steps), "--num-modes", "1", "--seed", "42", "--workers", "1",
            "--batch", str(args.batch), "--streams", str(args.streams), "--out-dir", str(output),
        ]
        reference = None
        timings = [[], []]
        for repeat in range(-1, args.repeats):
            for side in ((1, 0) if repeat >= 0 and repeat % 2 else (0, 1)):
                elapsed, files = trial(roots[side], command, output, count)
                if reference is None:
                    reference = files
                if files != reference:
                    changed = sorted(name for name in files.keys() | reference.keys()
                                     if files.get(name) != reference.get(name))
                    raise RuntimeError(f"{len(changed)} files differ, including {changed[:5]}")
                if repeat >= 0:
                    timings[side].append(elapsed)
    for label, times in zip(("Baseline", "Current"), timings, strict=True):
        print(f"{label}  {count / median(times):.1f} ligands/s  "
              + " ".join(f"{seconds:.4f}s" for seconds in times))
    print(f"{median(timings[0]) / median(timings[1]):.3f}x  {count} poses and CSV matched")


if __name__ == "__main__":
    main()
