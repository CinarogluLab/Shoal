# Tune CUDA streams against conventional workers

With the optional Windows or Linux x86-64 native build, run a pilot on an idle GPU using the
same receptor, ligand library and search settings as the production screen.
For fixed rigid Vina screening at 512 starts and 60 steps, use

```sh
shoal autotune --tune-streams --backend cuda --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --rounds 3 --finalists 48 --refine-steps 54 --num-modes 1 --sample-size 1024 --worker-counts 1 4 7 --batch-sizes 16 32 --report tuning.json
```

The pilot uses one reproducible sample for every measured run. It needs at
least 64 distinct files. Use at least 256 to fill four batches of 64, and
prefer a larger sample to reduce the impact of startup time.

1. After warm-up, the tuner runs a conventional reference with
   `--workers 1 --batch 64 --streams 0`.
2. It runs the requested worker and batch combinations with `--streams 0`
   and tests one worker at batch caps of 16, 32 and 64 with each stream
   count from one through four. The reference counts once if it is already in the grid.
3. It repeats the two fastest successful configurations twice each and
   recommends the best median throughput across three trials. A conventional
   winner has an explicit `--streams 0`. Apply the printed flags to the
   same production inputs and keep the same seed.

Timing covers dispatch, including worker setup, ligand loading, docking,
pose writes and score CSV output. Argument parsing, sample selection and
byte comparisons are outside the timer. Every successful run, including
each confirmation, must reproduce the entire reference CSV and every
PDBQT byte for byte. Fresh files at identical temporary paths keep the
CSV's pose paths comparable. A difference stops tuning without a
recommendation or report.

The optional JSON report records the stream count for each setting and
the number of successful comparisons against the reference. Failed runs
have a `null` time and cannot win. Without `--tune-streams`, the original
worker and batch sweep and report format apply.
