# Developing Shoal

## Where to start

| File | Responsibility |
| --- | --- |
| [shoal/cli.py](../shoal/cli.py) | Validate input and output paths, assign ligands to workers, and write PDBQT output. |
| [shoal/autotune.py](../shoal/autotune.py) | Tune CUDA streams or conventional workers through the production CLI dispatch path. |
| [shoal/_cuda_pipeline.py](../shoal/_cuda_pipeline.py) | Schedule independent CUDA streams and share read-only receptor maps. |
| [shoal/_stream_cli.py](../shoal/_stream_cli.py) | Overlap ligand input, GPU execution and ordered output reporting. |
| [shoal/survivors.cuh](../shoal/survivors.cuh) | Rank, filter and gather parent poses on CUDA for eligible batches. |
| [shoal/engine.py](../shoal/engine.py) | Own GPU sessions, build receptor maps, schedule pose search, and rank results. |
| [shoal/docking.cl](../shoal/docking.cl) | Build interaction maps, evaluate scores and gradients, relax poses, and filter near-duplicates. |
| [shoal/_cuda_backend.py](../shoal/_cuda_backend.py) | Adapt the shared kernels to CUDA C++, compile them, and manage CUDA streams and device buffers. |
| [shoal/structure.py](../shoal/structure.py) | Parse PDBQT atom records and torsion trees, and derive scoring types and interacting atom pairs. |
| [shoal/flexible.py](../shoal/flexible.py) | Parse split receptors and add side-chain atoms and torsions to each ligand's job. |
| [shoal/autogrid.py](../shoal/autogrid.py) | Check and read AutoGrid4 maps. |
| [shoal/gnina.py](../shoal/gnina.py) | Call an installed GNINA executable to rerank retained poses. |
| [scripts/build_native.py](../scripts/build_native.py) | Package the CLI, dependencies, and OpenCL and CUDA kernel sources for the host platform. |

## How a docking run is scheduled

For CUDA library screens, `cli._schedule` checks [automatic throughput eligibility](throughput.md#prepare-a-full-screen) before filling conventional defaults. `_AUTO_THROUGHPUT_BUDGETS` in `_cuda_pipeline.py` controls automatic selection for docking and tuning. `_THROUGHPUT_BUDGETS` controls explicit support. Keep `--standard` on both sides of conventional versus streamed parity tests. Verify that standard writes cannot overwrite an interrupted throughput checkpoint before `scores.csv` exists.

With `--streams 1` through `--streams 20`, one CUDA process holds the receptor maps. Each stream owns its pose buffers and handles separate batches. CPU threads overlap input and output with GPU work. For standard searches, the optional [tuner](stream-tuning.md) compares stream layouts against conventional output before recommending a setting.

The [throughput search](cuda-refinement.md#what-throughput-changes) explicitly changes reseeding and refinement. Keep the standard path unchanged when modifying it. The [throughput pilot](stream-tuning.md#tune-the-throughput-search) compares scores and pose bytes by ligand across streamed layouts of the same search. Test [checkpoint recovery](throughput.md#resume-after-an-interruption) separately from search accuracy.

The conventional path works as follows.

1. The CLI checks that output paths are unique before it assigns contiguous batches of ligand jobs to worker processes. Short libraries use fewer workers. The final worker also handles any partial tail batch.
2. Each worker creates a `DockingSession` on the selected GPU and reuses receptor maps across its batches. Each worker owns a GPU context. Within a worker, a writer thread saves finished poses while the next batch docks.
3. The session generates each ligand's initial pose population from its seed. A pose state stores translation, quaternion rotation, and torsions. For flexible docking the torsions include selected side chains, whose coordinates stay in the receptor frame.
4. On the GPU, one 32-lane workgroup cooperates on each candidate pose. The search relaxes candidates against receptor maps, keeps low-scoring distinct poses, and reseeds from them for each configured round. The final pass uses direct receptor contacts for receptor-based scoring and the supplied AutoGrid4 maps for AD4.
5. The session ranks and filters refined poses, then returns a `Result` for each ligand. A flexible result writes the matching side-chain coordinates into each PDBQT model. Optional GNINA reranking happens after the GPU search.

The CLI's `--workers` setting controls independent processes on one GPU. `--batch` caps the number of ligands in one worker's launch. The engine can split that batch further according to its memory estimate. `DockingSession.dock_many()` uses one session and batches one input list. It returns the results in input order even when it groups ligands by size internally.

The host derives `relax_batch` from the `relax` kernel body so single-ligand and batched launches use the same scoring and optimization code. If you change the `relax` signature, the initial pose index, or the packed job layout, inspect `_batch_source()` and `_relax_many()` together. Check single-ligand and batch outputs with the same seed, scorer, and explicitly selected refinement policy. Automatic staging may choose different policies according to the effective batch size.

The CUDA backend derives scoring and refinement kernels from that same source. Changes to vector
operations, relaxation scratch arrays, or barrier placement also need a CUDA
smoke test. CUDA packs two poses into a block, with independent scratch and
warp synchronization for each pose.

## Document code changes

Give Python modules, classes, and functions a docstring that explains their role. Describe units, return values, and side effects when they matter to callers. For OpenCL functions, use comments above the definition to explain the work per lane or workgroup, the meaning of packed fields, and any host-side assumptions.

## Use the Python API

From the repository root after installing Shoal, run this example with the included 1IEP inputs.

```python
from pathlib import Path

from shoal.engine import DockingSession, Search

example = Path("examples/1iep")
session = DockingSession(
    receptor=example / "receptor.pdbqt",
    center=(15.190, 53.903, 16.917),
    size=(20, 20, 20),
)
result = session.dock(example / "ligand.pdbqt", search=Search(), num_modes=1)
print(result.poses[0].affinity)
result.write("imatinib_out.pdbqt")
```

Keep the same session to dock more ligands against that receptor and box. For batched calls, `max_jobs` sets the cap for that session. Timing fields in each batched result describe the whole batch and are repeated across its ligands. For library throughput, time the full run and divide the number of successfully docked ligands by the elapsed seconds.

## Check a scheduling change

Run [the tuning pilot](../README.md#tune-gpu-batch-settings-optional) on representative ligands and confirm the selected flags on a larger screen. The tuner measures the time spent dispatching each sample, including setup and pose output. The JSON report records each trial. Keep the GPU, scoring function, search settings and inputs fixed when comparing versions.

For rigid Vina screening, the CUDA CLI can prepare a window of up to 16 batches in parallel with GPU work. It groups the jobs by kernel shape and writes the summary in input order. The device selection path uses a fixed refinement schedule and returns selected parent states to the CPU for reseeding. If a pair lies near the diversity cutoff, the engine falls back to the host-assisted selection for that ligand. Check the metadata offsets in both `engine.py` and `survivors.cuh` after changing the job layout.

## Run tests

```sh
python -m pip install -e . pytest
python -m pytest -q
```

The suite covers PDBQT parsing, map validation, scoring, flexible torsions, GNINA output handling, and worker sharding. The CLI worker test checks that serial and concurrent runs produce the same poses and that successful outputs survive a malformed ligand. Install the CUDA extra with `python -m pip install -e ".[cuda]"` on an NVIDIA machine to exercise CUDA selection. The CUDA tests check exact pose and energy agreement, ties, near-cutoff distances and large final launches. Tests for a backend can skip if its runtime or hardware is unavailable. Before changing a scoring function, run the scorer and flexible docking tests on an actual GPU.

See [Build from source](../README.md#build-from-source) to package an executable.
