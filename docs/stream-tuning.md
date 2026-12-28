# Tune CUDA streams on one GPU

Use a representative sample on an idle GPU. A stream is a queue of work
inside one CUDA process. Batches on separate streams use the same receptor
maps but have their own pose buffers. More streams can hide time spent
moving data, until the GPU, host or file system becomes the limiting factor.

## Run a pilot

Follow the [stream setup](../README.md#high-throughput-screening-on-nvidia-gpus)
first. Keep the receptor, box, library, GPU, seed and search settings the same
as in production. This example requires working stream support.

```sh
shoal autotune --tune-streams --backend cuda --warp-reduce --device 0 --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --sample-size 2048 --report tuning.json
```

Without `--tune-streams`, the tuner detects eligible CUDA screens and uses
the same stream grid. It falls back to conventional workers for other jobs
and explains why a CUDA job couldn't use streams. A normal docking command
doesn't run a pilot or load an earlier report.

| Goal | Options to add to the pilot |
| --- | --- |
| Try one process with 1–20 streams and batch caps 16, 32 and 64 | None |
| Test a narrower range | `--stream-counts 2 3 4 --batch-sizes 32 64` |
| Compare streams with conventional workers | `--worker-counts 1 2 4` |
| Compare conventional workers only | Replace `--tune-streams` with `--no-tune-streams` |

`--stream-counts` requires streaming. `--batch-sizes` controls both paths
when comparing them. The conventional-only defaults are 1, 4, 7, 10 and 12
workers at caps of 8, 16 and 32. Stream trials always use one process.

## How Shoal picks a configuration

1. Shoal samples up to `--sample-size` distinct ligand files (default 2,048 for streams and 1,024 for workers).
   Stream tuning needs at least 64 files for the reference. Configurations
   without a full batch per stream or worker are skipped. Use at least 1,280
   ligands for the full stream grid (20 × 64).
2. After warm-up, a stream pilot runs a conventional reference with
   `--workers 1 --batch 64 --streams 0`. Every successful trial, including
   confirmations, must reproduce its score CSV and all PDBQT files byte for
   byte. A mismatch stops tuning without a recommendation.
3. The tuner measures the other configurations in randomized order. It
   repeats the two fastest successful ones twice each and recommends the
   highest median throughput across three trials. The JSON report records
   times, settings and verification counts. A failed trial has a `null`
   time and cannot win.

Timing covers dispatch, worker setup, ligand loading, docking and pose
output. Stream pilots also time the score CSV. Argument parsing, sample
selection and byte comparisons are outside the timer. The tuner discards
temporary outputs and never changes the scoring function or search budget.

## Use the result

Copy the recommended flags into your full screening command. For example,
a recommendation of `--workers 1 --batch 32 --streams 7` gives

```sh
shoal --backend cuda --warp-reduce --device 0 --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --workers 1 --batch 32 --streams 7 --out-dir docked
```

Keep the original search settings, device and seed. A winner with
`--streams 0` uses conventional workers. If rates are close, compare the
leading settings on a larger sample before committing a long screen.
Retune after changing the GPU, host, storage, input distribution, backend,
software version, starts or steps. Reuse the flags on equivalent machines.
