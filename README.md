# Shoal

Shoal docks prepared small molecules into protein binding sites on a GPU. It supports single-ligand docking, library screening, and flexible receptor side chains. The default scoring function is Vina. Shoal uses OpenCL by default and supports [experimental CUDA docking](#experimental-cuda-backend) on NVIDIA GPUs.

[First docking job](#run-your-first-docking-job) · [Screen a library](#screen-a-ligand-library) · [Tune one GPU](#tune-gpu-batch-settings-optional) · [Flexible docking](#dock-with-flexible-receptor-side-chains)

[Read the preprint](https://arxiv.org/abs/2612.07960) · [How to cite Shoal](#citation)

![Animation of the Shoal docking workflow, from receptor interaction grids to ranked ligand poses](docs/media/shoal.gif)

[Download the original MP4](docs/media/shoal.mp4?raw=true)

## Install

Download a precompiled bundle from the [latest release](https://github.com/QuantumAI4Bio/Shoal/releases/latest). Windows and Linux x86-64 bundles support optional CUDA setup. Run `shoal --version` to check your build. The optional tuner is available in v0.1.3 and later. For the [new CUDA optimizations](#cuda-library-screening-in-014), use v0.1.4 or later, or [install the current source](#build-from-source). Retune after upgrading.

| Platform | Release archive |
| --- | --- |
| Windows x86-64 | `shoal-windows-x86_64.zip` |
| Linux x86-64 | `shoal-linux-x86_64.tar.gz` |
| macOS Apple Silicon | `shoal-macos-arm64.tar.gz` |
| macOS Intel | `shoal-macos-x86_64.tar.gz` |

Extract the entire archive and open a terminal in the extracted `shoal/` directory. Keep `_internal/` beside the executable. OpenCL docking on Windows and Linux needs a GPU driver with OpenCL support. The Linux bundles require glibc 2.35 or newer. OpenCL docking on Linux also needs a vendor OpenCL ICD. The macOS bundles use Apple's OpenCL framework.

### Run your first docking job

On Windows PowerShell, run these commands in the extracted folder.

```powershell
.\shoal.exe --version
.\shoal.exe --list-devices
.\shoal.exe --receptor examples/1iep/receptor.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1iep/box.txt --out 1iep_docked.pdbqt
```

On Linux or macOS, use the executable in the extracted folder.

```sh
./shoal --version
./shoal --list-devices
./shoal --receptor examples/1iep/receptor.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1iep/box.txt --out 1iep_docked.pdbqt
```

The example redocks imatinib and writes ranked poses to `1iep_docked.pdbqt`. The commands below use `shoal`. From a bundle, use `.\shoal.exe` on Windows or `./shoal` on Linux and macOS. From a Python installation, `python -m shoal` also works.

### GPU setup and troubleshooting

If `--list-devices` reports no OpenCL GPU, check the GPU driver and its OpenCL runtime. On Linux, the vendor runtime must register an OpenCL ICD. See the [PyOpenCL driver guide](https://documen.tician.de/pyopencl/misc.html).

Use `--device 0` or a unique substring such as `--device 4090` to select a listed GPU. Shoal normally prefers a discrete GPU. On a GPU with limited memory, try the included [batch walkthrough](examples/README.md#batch-screening-and-score-csv) with `--workers 1 --batch 4` for a single OpenCL context and a smaller batch.

## Prepare your inputs

For Vina docking, provide a receptor PDBQT, a ligand PDBQT, and a search box that covers the binding site. The walkthroughs work from the extracted bundle or the repository root.

- [Rigid-receptor docking with 1IEP](examples/README.md#rigid-receptor-docking-with-1iep) redocks imatinib into ABL kinase.
- [Flexible-receptor docking with 1FPU](examples/README.md#flexible-receptor-docking-with-1fpu) docks imatinib while allowing the Thr315 side chain to move.
- [Batch screening and score CSV](examples/README.md#batch-screening-and-score-csv) screens two prepared ligands and shows how to inspect the results.

A Vina-style box file specifies `center_x`, `center_y`, `center_z` and `size_x`, `size_y`, `size_z` in Å. You can also pass `--center X Y Z --size X Y Z`. Each output PDBQT contains ranked models and their docking scores.

For your own run, prepare receptors and ligands with [Meeko](https://meeko.readthedocs.io/) or an equivalent PDBQT preparation tool.

## Screen a ligand library

To try a batch with the bundled examples, run this command from the repository or extracted bundle root.

```sh
shoal --receptor examples/1iep/receptor.pdbqt --config examples/1iep/box.txt --ligand-index examples/screen.txt --out-dir example-screen --num-modes 1
```

Check `example-screen/scores.csv` for two rows with `status=ok`. For your own screen, put one prepared ligand per `.pdbqt` file directly in `ligands/` and keep the receptor outside that directory. The directory scan covers only the top level. Request one output mode when you only need the top pose for each compound.

```sh
shoal --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --out-dir docked --num-modes 1
```

For a specific ligand list, replace `--ligand-dir ligands` with `--ligand-index ligands.txt`. Put one PDBQT path on each line. Relative paths resolve from the directory containing the index. Blank lines and lines starting with `#` are ignored. You can also give several paths after `--ligand`. Shoal checks every supplied input path before docking.

Library runs default to `./docked/` and write one `<ligand>_out.pdbqt` file per input. Use unique ligand basenames and keep the input and output folders separate. If any destination already exists, the run stops before docking. Choose a new directory for a new run, or explicitly pass `--overwrite` to replace results at those paths.

Open `scores.csv` in the output directory for one row per input in input order. Use `--summary PATH` for a different CSV location or to request one for a single-ligand run. The CSV records the ligand path, the score of its top-ranked pose, the planned pose path, a status, any error, and CNNscore when available. Failed rows have blank scores, and the CLI exits nonzero if any ligand fails. Successful pose files are still available. To rank Vina results, filter for `status=ok` and sort `best_score` from lowest to highest.

### High-throughput screening on NVIDIA GPUs

For a fast first pass, [set up CUDA](#experimental-cuda-backend) and try **512 starts, 60 steps, and one output pose**. Replace the paths with your prepared inputs. The standard CUDA path can divide the library among four processes on one GPU.

```sh
shoal --backend cuda --device 0 --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --workers 4 --batch 16 --out-dir docked-cuda
```

**Choose the search budget first.** The 512-start screen explores fewer starting poses than the default 2,048. Check pose recovery or enrichment on a representative set before scaling up. Then [tune the worker count and batch cap](#tune-gpu-batch-settings-optional) at that budget. The best pair depends on the GPU, host CPU, receptor and library.

### Try multiple CUDA streams in one process

On **Windows or Linux x86-64**, a source checkout can also interleave independent batches in one CUDA context. The streams share receptor maps and keep separate search buffers. They can overlap transfers and computation while CPU threads read and write prepared PDBQT files. The number of streams is independent of the 32 threads that cooperate on each pose.

Install the [CUDA dependencies](#build-from-source) in an editable checkout with `python -m pip install -e ".[cuda]"`. With g++ 11 or newer on Linux (see [Linux setup](docs/linux-streams.md)), or MSVC x64 and the Windows SDK on Windows, run the following from this repository. The helper builds a local host library. Prebuilt 0.1.4 executables do not contain this feature.

```sh
python scripts/build_cuda_host.py
python -m shoal --backend cuda --warp-reduce --starts 512 --steps 60 --num-modes 1 --workers 1 --streams 3 --batch 64 --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --out-dir docked-streams
```

To [compare one to four streams against conventional workers](docs/stream-tuning.md) with the same inputs and verify the output poses and scores, run this optional pilot on an idle GPU.

```sh
python -m shoal autotune --tune-streams --backend cuda --warp-reduce --starts 512 --steps 60 --num-modes 1 --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --sample-size 2048 --worker-counts 1 2 4 --batch-sizes 16 32 64 --report tuning.json
```

The pilot compares 1–4 CUDA streams at batch caps of 16, 32 and 64 against conventional worker layouts. It times the two leading configurations twice more and recommends the fastest median. Apply the printed settings to the full screen. Retune after changing the GPU, library, receptor, search budget or I/O environment. On machines without the optional native build, omit `--tune-streams` to compare workers and batch sizes. Nothing runs at installation time.

Streaming requires rigid default Vina scoring, warp reduction, fixed refinement, one output mode, the standard round and finalist counts, and batch caps from 2 to 64. Supported starts/steps are 256/60, 512/60, 1024/60, 2048/60 and 2048/120. Verify each budget against conventional output before production. Omit `--streams` for flexible receptors, other scoring functions, staged refinement, more output modes or other platforms. Multiple independent processes remain available through the regular path.

### Default settings and GPU workers

| Option | Default | What it controls |
| --- | ---: | --- |
| `--scoring` | Vina | Scoring function for search and refinement. |
| `--starts` | 2,048 | Initial candidate poses per ligand. Increase for a broader search. |
| `--steps` | 60 | Relaxation iterations in each search round. |
| `--rounds` | 3 | Reseeding rounds after the initial search. |
| `--finalists` | 48 | Candidate poses retained for reseeding and final refinement. |
| `--refine-steps` | 54 | Iterations in the final pose refinement. |
| `--num-modes` | 9 | Maximum number of poses written per ligand. |
| `--seed` | 42 | Random seed for the pose search. |
| `--workers` | 7 | Maximum concurrent Shoal processes on the selected GPU. |
| `--streams` | 0 | Set 1–4 to opt into the Windows or Linux x86-64 CUDA pipeline. It uses one worker and defaults to batch 64 unless specified. |
| `--batch` | 16 | Maximum number of ligands grouped into one batch per worker. |

Each worker receives a **disjoint** set of ligands and creates its own GPU context. Shoal starts at most one worker per full batch. Single-ligand runs stay in one process. Set `--workers 1` to use one GPU context. If a GPU has limited memory, try fewer workers or a smaller batch cap.

OpenCL workers automatically share read-only receptor maps on compatible NVIDIA GPUs on Windows and Linux. Other configurations, including CUDA, give each worker its own maps. With OpenCL, use `--no-share-receptor-maps` for private maps or `--share-receptor-maps` to require sharing.

The default uses fixed refinement. `--staged` gives every candidate a short initial pass and continues selected candidates. `--auto-stage` chooses between fixed and staged refinement from the search budget and the effective first GPU batch in each worker. `--warp-reduce` enables NVIDIA-specific energy reduction. These search options can change the poses found. Starts and steps control different parts of search and have no numerical equivalence to Vina’s exhaustiveness.

Run `shoal --help` for the full option list.

### Tune GPU batch settings (optional)

Run `shoal autotune` when you want to find a fast combination of **worker processes per GPU** (`--workers`) and **ligands per batch per worker** (`--batch`). Tuning is opt-in. A normal docking job never starts a tuning run, and tuning leaves the defaults unchanged.

**1. Run a short pilot on an idle GPU.** Use the same prepared library, receptor, box and search options you plan to use for production. This example tests one, four and seven processes on GPU 0 at batch caps of 16 and 32. Run the command once, with no other docking jobs on that GPU.

```sh
shoal autotune --backend cuda --device 0 --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --sample-size 1024 --worker-counts 1 4 7 --batch-sizes 16 32 --report tuning.json
```

For OpenCL, change `--backend cuda` to `--backend opencl` in both commands. Omit `--warp-reduce` on non-NVIDIA GPUs. You can substitute `--ligand-index ligands.txt` for `--ligand-dir ligands`.

**2. Read the recommendation.** The tuner warms up the GPU and uses the same random sample for each combination. It retests the two fastest successful combinations twice each and chooses the higher median throughput over three trials. Look for a line like this one from a 1,024-ligand pilot on an RTX 4090.

```text
Recommended: --workers 4 --batch 32 (506.64 ligands/s, median of 3 trials)
```

The rate includes worker setup and temporary pose output. The pilot discards its poses. The optional JSON report saves the GPU, driver, search settings, trial times and `recommendation`. Use a new report filename for each run.

**3. Run the full screen.** Copy the two recommended flags into your normal command. For the example result above, use the following command. Replace `4` and `32` with your own result.

```sh
shoal --backend cuda --device 0 --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --workers 4 --batch 32 --out-dir docked-tuned
```

**Choosing the tuning grid**

- Omit `--worker-counts` and `--batch-sizes` to try the default grid of 1, 4, 7, 10 and 12 workers with caps of 8, 16 and 32. For a denser sweep, use `--worker-counts 1 2 3 4 5 6 7 8 9 10 --batch-sizes 8 16 32 64`.
- The sample is capped at the available number of ligands. Each combination needs at least `workers × batch` distinct ligand files. Smaller samples skip combinations that cannot fill one batch per worker. The six-way pilot above needs at least 224 files. The two-ligand example is only a functional check.
- Increase `--sample-size` for a long production screen if startup time dominates or the finalists are close. For limited GPU memory, try `--worker-counts 1 2 4 --batch-sizes 4 8 16`. See `shoal autotune --help` for all options.

**Retune whenever you change `--starts`, `--steps`, the backend or the Shoal version.** Match scoring, output modes and refinement options too. Use fixed refinement in both commands, or add `--staged` to both. The tuner excludes `--auto-stage` because the selected search mode can depend on batch size. The tuner measures throughput only. It does not select a search budget or evaluate pose accuracy.

For cloud jobs, tune once per GPU model and host configuration on a representative sample. Reuse the winning flags on equivalent VMs and Spot replacements. Launch one Shoal command per GPU and let its workers split the library. Retune when the hardware, receptor or library composition changes substantially.

## Experimental CUDA backend

CUDA is available in v0.1.3 and newer on Windows and Linux x86-64 with an NVIDIA
driver compatible with CUDA 12.9.

- **Python installation.** Run `python -m pip install ".[cuda]"` from the repository root in an activated environment.
- **Executable bundle.** Use a [v0.1.3 or newer release bundle](https://github.com/QuantumAI4Bio/Shoal/releases/latest) or [build one from source](#build-from-source) with CPython 3.12. Then run `.\shoal.exe install-cuda` on Windows or `./shoal install-cuda` on Linux from the extracted bundle. This one-time setup downloads the CUDA dependencies to `cuda-runtime/`. Keep that directory and `_internal/` with the executable when moving the bundle.

Check the GPU, then run the prepared example:

```sh
shoal --backend cuda --list-devices
shoal --backend cuda --warp-reduce --receptor examples/1iep/receptor.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1iep/box.txt --out 1iep_cuda.pdbqt
```

For library screening, add `--backend cuda --warp-reduce` to the
screening command. Pass the same flags to [the autotuner](#tune-gpu-batch-settings-optional)
to select worker and batch settings for CUDA. CUDA compiles and caches
its kernels on first use. Backend selection can change the poses and scores
found at the same seed.

### CUDA library screening in 0.1.4

The CUDA optimizations run automatically for eligible searches. The [fast first-pass command](#high-throughput-screening-on-nvidia-gpus) uses fixed refinement, a rigid receptor and Vina scoring.

- **Batch preparation.** Shoal groups ligands by GPU kernel size within a window and prepares the next window while the GPU docks the current one. This requires more than one batch per worker and a batch cap above one. Either `--auto-stage` or `--no-sort-batches` disables this grouping. The CSV still follows input order.
- **Pose selection.** For eligible fixed searches with up to 2,048 candidate poses per ligand and up to 256 finalists, CUDA ranks and selects parents on the GPU. Borderline distance comparisons can fall back to CPU-assisted selection.
- **Duplicate checks.** The distance calculation stops as soon as the partial sum proves two poses are too far apart to be duplicates.
- **Final refinement.** Larger launches can refine the default 48 finalists for each of 16 ligands together.

These changes keep the scoring function and search budget fixed. The gains depend on the workload. Use the [optional tuner](#tune-gpu-batch-settings-optional) to remeasure scheduling on your GPU after upgrading.

## Choose a scoring function

`--scoring` selects the function used for pose search and refinement. Use the same scoring function when comparing scores across compounds.

| Value | Scoring function | Inputs |
| --- | --- | --- |
| `vina` | AutoDock Vina. This is the default. | Receptor PDBQT and box |
| `vinardo` | Vinardo | Receptor PDBQT and box |
| `ad4` | AutoDock4 | AutoGrid4 maps |
| `dkoes_scoring` | smina’s dkoes preset with charge-dependent solvation | Receptor PDBQT and box |
| `dkoes_fast` | smina’s faster dkoes preset | Receptor PDBQT and box |

```sh
shoal --scoring vinardo --receptor receptor.pdbqt --config box.txt --ligand ligand.pdbqt --out vinardo_out.pdbqt
shoal --scoring ad4 --maps receptor --ligand ligand.pdbqt --out ad4_out.pdbqt
```

For `ad4`, pass the prefix of the affinity, electrostatic, and desolvation map files. In the example these include `receptor.C.map`, `receptor.e.map`, and `receptor.d.map`. The maps specify the box and grid spacing. Include maps for all atom types used in the run.

Vina weights can be overridden with `--vina-weights GAUSS1 GAUSS2 REPULSION HYDROPHOBIC HBOND`. The CLI also supports optional GNINA reranking after a Shoal search. Install [GNINA](https://github.com/gnina/gnina) separately. Add `--gnina-rescore` for the executable on `PATH` or `--gnina-rescore /path/to/gnina`. Set `--gnina-model MODEL` to choose a model and supply `--gnina-receptor PATH` when starting from AutoGrid maps. GNINA ranks retained poses by CNNscore. Shoal still generates and optimizes them with `--scoring`.

See the [smina scoring presets](https://github.com/mwojcikowski/smina/blob/master/src/lib/builtinscoring.cpp) and [AutoDock Vina scoring guide](https://autodock-vina.readthedocs.io/en/latest/docking_basic.html).

## Dock with flexible receptor side chains

The [runnable 1FPU walkthrough](examples/README.md#flexible-receptor-docking-with-1fpu) includes the prepared ligand, split receptor, and search box.

Choose the side chains during receptor preparation. Generate a rigid receptor PDBQT and a matching flexible-residue PDBQT with `BEGIN_RES` and `END_RES` records and torsion branches. Keep the two atom sets disjoint. Shoal keeps the backbone and side-chain anchors fixed while it optimizes the selected side-chain torsions alongside ligand translation, orientation, and torsions.

For example, Meeko can mark chain A residue 315 as flexible in a protonated receptor PDB.

```sh
mk_prepare_receptor.py -i receptorH.pdb -o receptor -p -v --box_center 15.190 53.903 16.917 --box_size 20 20 20 -f A:315
shoal --receptor receptor_rigid.pdbqt --flex receptor_flex.pdbqt --config receptor.box.txt --ligand ligand.pdbqt --out flex_out.pdbqt
```

Use the box and residue IDs appropriate for your receptor. Every output model includes the ligand pose and matching side-chain coordinates. All five search scoring functions support flexible side chains. For AutoDock4, generate maps from the rigid part alone and supply `--scoring ad4 --maps PREFIX --flex receptor_flex.pdbqt`. GNINA can rerank flexible poses using each pose’s own receptor conformation. The engine accepts up to 128 atoms and 32 torsions per ligand, and up to 256 atoms and 96 torsions across the ligand and moving side chains combined. See the [split-receptor preparation walkthrough](https://autodock-vina.readthedocs.io/en/latest/docking_flexible.html).

## Build from source

Use Python 3.10 or newer. Release builds use Python 3.12. Clone the source, then install and run the Python CLI on Windows or Linux.

```sh
git clone https://github.com/QuantumAI4Bio/Shoal.git
cd Shoal
python -m pip install .
python -m shoal --list-devices
```

For CUDA on a supported NVIDIA GPU, run these commands in the repository root using the same Python environment. Check the version and device list before starting a screen.

```sh
python -m pip install ".[cuda]"
python -m shoal --version
python -m shoal --backend cuda --list-devices
```

Build bundles natively for each OS and architecture. On Windows and Linux, activate a Python virtual environment and run the following.

```sh
python -m pip install . "pyinstaller>=6.12,<7"
python scripts/build_native.py --output-root dist --archive
```

On macOS, use a native Miniforge installation for your architecture to build with the Apple OpenCL bridge.

```sh
conda create -n shoal-build -c conda-forge python=3.12 pip "pyopencl>=2024.3" ocl_icd_wrapper_apple pyinstaller
conda activate shoal-build
python -m pip install --no-deps .
python scripts/build_native.py --output-root dist --archive
```

The executable and its libraries are under `dist/<platform>/shoal/`. The archive goes in `dist/`. The build bundles Python, Shoal, and the kernel sources. Build with CPython 3.12 on Windows or Linux x86-64 to use the optional `install-cuda` command. Run `--list-devices` or `--backend cuda --list-devices` and the one-ligand example on the target machine to verify GPU execution.

To run the tests, install `pytest` and run `python -m pytest -q`. The OpenCL and CUDA tests require their respective runtimes and hardware. Install the `cuda` extra to run the CUDA selection tests.

The [developer guide](docs/development.md) covers the source layout, GPU kernels, and Python API.

## Reproduce the paper's backend benchmark

The paired OpenCL and CUDA screen used one RTX 4090, 10,000 prepared
ZINC ligands, and the 2BM2 receptor. Both backends used Vina scoring,
512 starts, 60 steps, seven workers, a batch cap of 16, and warp reduction.
Each worker used private receptor maps. The script runs three paired trials
by default and includes pose output in the timing.

With the [CUDA Python installation](#experimental-cuda-backend) and
`nvidia-smi` available, run the [benchmark script](scripts/benchmark_cuda.py)
from the repository root. Supply your prepared ligand directory, receptor
PDBQT, and box. Use the paper's inputs for a like-for-like reproduction,
and run a short untimed screen on each backend first to warm its kernel cache.

```sh
python scripts/benchmark_cuda.py --ligands ligands --receptor receptor.pdbqt --config box.txt --count 10000 --device 4090 --output cuda-comparison
```

The script takes the first `--count` ligand files in sorted filename order.
Choose an output directory that does not exist. Open `results.json` there
for the timings, GPU utilization, peak memory, and paired score differences.

## Citation

If you use Shoal in your research, please cite the [arXiv preprint](https://arxiv.org/abs/2612.07960).

```bibtex
@misc{nigam2026shoal,
  title        = {{Shoal}: Hundreds of docked ligands per second on a single {GPU}},
  author       = {Nigam, AkshatKumar and Setiadi, Jeffry and Gorgulla, Christoph},
  year         = {2026},
  eprint       = {2612.07960},
  archivePrefix = {arXiv},
  primaryClass = {q-bio.BM},
  url          = {https://arxiv.org/abs/2612.07960}
}
```

## License

Shoal is licensed under the [GNU General Public License, version 2](LICENSE). The example fixtures and the Apple OpenCL bridge include separate third-party license notices.
