# Linux x86-64 CUDA streaming

## Build and check the CPU host

Use a writable source directory on Ubuntu 22.04 or 24.04 x86-64, Python 3.10 or 3.12
and g++ 11 or newer. Run from the source root in Bash. Use sudo for apt-get
if needed. The editable install keeps the loader next to this checkout's
`native/build/shoal_cuda_host.so`. Rebuild on each target image. The package
imports PyOpenCL even when using CUDA, so include the OpenCL loader.

```bash
set -e
apt-get update
apt-get install -y g++ python3 python3-venv ocl-icd-libopencl1
python3 -m venv .venv
PY="$PWD/.venv/bin/python"
"$PY" -m pip install -U pip
"$PY" -m pip install -e '.[cuda]' pytest
"$PY" scripts/build_cuda_host.py
"$PY" -c 'from shoal._stream_cli import check_host; check_host()'
"$PY" -m pytest -q tests/test_cuda_host.py tests/test_structure.py tests/test_autotune_streams.py tests/test_stream_cli.py -k 'not test_stream_outputs_match_reference'
```

The helper uses C++17, `-O2 -fno-fast-math -ffp-contract=off`, PIC and a
shared library. Set `CXX=g++-12` if needed. No nvcc or GPU is used by this
build or CPU check. Windows keeps the same helper and MSVC `/fp:precise`.

## Validate on the separate GPU deployment

Use an NVIDIA driver compatible with the installed CUDA bindings and device.
Confirm the expected device appears, then check the pilot budgets first.

```bash
PY="$PWD/.venv/bin/python"
"$PY" -m shoal --backend cuda --list-devices
"$PY" -m pytest -q -rs tests/test_stream_cli.py::test_stream_outputs_match_reference -k '256 or 1024'
```

Require two passes and zero skips. Omit the `-k` filter to check all five
budgets. Each case runs 17 inputs at batch 4 with 0, 1 and 3 streams. It
compares the full ordered CSV and all pose files at identical paths. The
comparison is against conventional execution on the same OS, GPU and
software environment. Linux poses use LF, Windows poses use CRLF and CSV
uses the existing csv.writer dialect on both.

For a representative pilot, set RECEPTOR, BOX and LIGANDS to absolute
paths. Use at least 256 distinct ligand files to fill four batches. Use
a fresh report path per run and the intended production seed.

```bash
set -e
for starts in 256 1024; do
  "$PY" -m shoal autotune --tune-streams --backend cuda --warp-reduce \
    --receptor "$RECEPTOR" --config "$BOX" --ligand-dir "$LIGANDS" \
    --starts "$starts" --steps 60 --rounds 3 --finalists 48 --refine-steps 54 \
    --seed 1 --num-modes 1 --sample-size 256 --worker-counts 1 --batch-sizes 64 \
    --report "pilot-${starts}-60.json"
done
```

Check each report for byte equivalence and successful timings at the
intended settings. A null timing means that trial failed. The tuner uses
one worker at batch caps 16, 32 and 64 with 1–4 streams and repeats the two fastest
settings. See [stream tuning](stream-tuning.md) for wider worker sweeps.

The supported budgets are 256/60, 512/60, 1024/60, 2048/60 and 2048/120. Keep rigid default Vina, warp reduction,
one worker, one mode, default sorting and shapes, fixed refinement 3/48/54,
a nonnegative seed, batch 2–64 and 1–4 streams. Use a separate fresh output
directory on a local Linux filesystem for each screen. Overwrites use
the Python writer. Confirm parity before production use.
