# Shoal

Shoal docks prepared small molecules into protein binding sites on a GPU. It supports single-ligand docking, library screening, and flexible receptor side chains. The default scoring function is Vina. Shoal uses OpenCL by default and supports [experimental CUDA docking](#experimental-cuda-backend) on NVIDIA GPUs.

[First docking job](#run-your-first-docking-job) · [Screen a library](#screen-a-ligand-library) · [Tune one GPU](#tune-gpu-batch-settings-optional) · [Flexible docking](#dock-with-flexible-receptor-side-chains)

[Read the preprint](https://arxiv.org/abs/2612.07960) · [How to cite Shoal](#citation)

![Animation of the Shoal docking workflow, from receptor interaction grids to ranked ligand poses](docs/media/shoal.gif)

[Download the original MP4](docs/media/shoal.mp4?raw=true)

## Install

Download a precompiled bundle from the [latest release](https://github.com/QuantumAI4Bio/Shoal/releases/latest). All four bundles support OpenCL. Starting with v0.1.5, the Windows and Linux x86-64 bundles include the native helper for [CUDA streams](#high-throughput-screening-on-nvidia-gpus) and the [stream tuner](#tune-gpu-batch-settings-optional). Run `install-cuda` once to enable CUDA on a compatible NVIDIA GPU.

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

For a fast first pass with a rigid receptor, start with **one Shoal process per GPU**. CUDA streams let that process work on several batches at once using a single copy of the receptor maps. Each batch contains different ligands. The stream count is separate from the 32 GPU threads that cooperate to refine one pose.

**1. Set up streaming.** Use an NVIDIA driver compatible with CUDA 12.9 on Windows or Linux x86-64.

**Precompiled bundle (v0.1.5 or newer).** Open a terminal in the extracted `shoal/` directory and run the commands for your platform. The first command downloads the CUDA runtime into `cuda-runtime/`. You can then go straight to step 2 without installing Python or a compiler.

| Platform | One-time setup | Check the GPU |
| --- | --- | --- |
| Windows PowerShell | `.\shoal.exe install-cuda` | `.\shoal.exe --backend cuda --list-devices` |
| Linux | `./shoal install-cuda` | `./shoal --backend cuda --list-devices` |

**Building from source.** Use MSVC x64 with the Windows SDK or g++ 11 or newer. From an activated Python environment, run the following. Skip the first two lines if you're already in the source directory. See the [Linux walkthrough](docs/linux-streams.md) for system packages.

```sh
git clone https://github.com/QuantumAI4Bio/Shoal.git
cd Shoal
python -m pip install -e ".[cuda]"
python scripts/build_cuda_host.py
shoal --backend cuda --list-devices
```

**2. Pick a search budget.** We use **512 starts, 60 steps and one output pose** for a fast first pass. This explores fewer initial poses than the default 2,048 starts. Check pose recovery or enrichment on a representative set before scaling up.

**3. Screen the library.** Replace the input paths below. Three streams with up to 64 ligands per batch are a starting point. To find the best combination for your GPU, [run the optional tuner](#tune-gpu-batch-settings-optional) first.

```sh
shoal --backend cuda --device 0 --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --streams 3 --batch 64 --out-dir docked-cuda
```

On one RTX 4090, this configuration screened 100,000 prepared ZINC ligands against 2BM2 at a median **2,469 ligands/s** over three runs. This includes reading the prepared files and writing poses. Rates depend on molecular complexity, GPU, host CPU and storage.

Streaming supports fixed refinement with the default Vina weights, `--warp-reduce`, `--num-modes 1`, and the standard rounds, finalists and final refinement settings. Supported starts/steps are 256/60, 512/60, 1024/60, 2048/60 and 2048/120. Keep sorting and shape specialization enabled. For flexible receptors, other scoring functions, staged refinement or multiple poses, omit `--streams` to use conventional workers.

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
| `--workers` | 7 | Maximum processes per GPU for conventional runs. Streaming uses one. |
| `--streams` | 0 | Set 1–20 to overlap batches in one CUDA process. Zero selects conventional execution. |
| `--batch` | 16 | Maximum ligands per batch. Streaming defaults to 64 and accepts 2–64. |

In conventional runs, each worker receives a **disjoint** set of ligands and creates its own GPU context. Shoal starts at most one worker per full batch. Single-ligand runs stay in one process. Set `--workers 1` to use one GPU context. If a GPU has limited memory, try fewer workers or a smaller batch cap.

OpenCL workers automatically share read-only receptor maps on compatible NVIDIA GPUs on Windows and Linux. Independent CUDA processes each have their own maps. All streams within one process share its maps. With OpenCL, use `--no-share-receptor-maps` for private maps or `--share-receptor-maps` to require sharing.

The default uses fixed refinement. `--staged` gives every candidate a short initial pass and continues selected candidates. `--auto-stage` chooses between fixed and staged refinement from the search budget and the effective first GPU batch in each worker. `--warp-reduce` enables NVIDIA-specific energy reduction. These search options can change the poses found. Starts and steps control different parts of search and have no numerical equivalence to Vina’s exhaustiveness.

Run `shoal --help` for the full option list.

### Tune GPU batch settings (optional)

Run `shoal autotune` once on an idle GPU using the same inputs and search settings as your planned screen. Tuning is optional. Installing Shoal or launching a normal docking job never starts a pilot or changes your defaults.

```sh
shoal autotune --backend cuda --device 0 --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --sample-size 2048 --report tuning.json
```

For eligible CUDA screens, the tuner tries **1–20 streams at batch caps of 16, 32 and 64** in a single process. It compares each successful trial's score CSV and every pose file byte for byte with a conventional one-process run. A mismatch stops the pilot. The tuner repeats the two fastest settings twice each, then prints the one with the highest median throughput over three trials.

Copy the flags on the `Recommended:` line into the screening command above, replacing the corresponding options. For example, if the tuner picks seven streams at batch 32, use `--workers 1 --streams 7 --batch 32`. A recommendation of `--streams 0` selects conventional execution. Use a fresh filename for each JSON report.

- **Sample size.** Use at least 1,280 distinct ligands to fill all 20 streams at the largest cap. For a quicker pilot, add `--stream-counts 1 2 3 4 6 8 12 16 20`. Confirm close results on a larger sample. More streams need more memory and can be slower.
- **Other configurations.** For OpenCL or CUDA jobs that cannot stream, the tuner tests conventional workers and batch sizes. Use `--tune-streams` to require stream support, `--no-tune-streams` for workers only, or `--worker-counts 1 2 4` to include those worker layouts alongside eligible streams. See [tuning options and verification](docs/stream-tuning.md).
- **When to retune.** Repeat the pilot after changing starts, steps, scoring, output modes, refinement, backend or Shoal version. Retune for a new GPU model or substantial changes to the receptor, library, host or storage. On equivalent cloud VMs, reuse the chosen flags and start one command per GPU.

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
to select a schedule for your workload. CUDA compiles and caches
its kernels on first use. Backend selection can change the poses and scores
found at the same seed.

### Conventional CUDA screening

The following optimizations also work without streams for eligible searches.

- **Batch preparation.** Shoal groups ligands by GPU kernel size within a window and prepares the next window while the GPU docks the current one. This requires more than one batch per worker and a batch cap above one. Either `--auto-stage` or `--no-sort-batches` disables this grouping. The CSV still follows input order.
- **Pose selection.** For eligible fixed searches with up to 2,048 candidate poses per ligand and up to 256 finalists, CUDA ranks and selects parents on the GPU. Borderline distance comparisons can fall back to CPU-assisted selection.
- **Duplicate checks.** The distance calculation stops as soon as the partial sum proves two poses are too far apart to be duplicates.
- **Final refinement.** Larger launches can refine the default 48 finalists for each of 16 ligands together.

These changes keep the scoring function and search budget fixed. The gains depend on the workload. Use the [optional tuner](#tune-gpu-batch-settings-optional) to remeasure scheduling on your GPU after upgrading.

## Choose a scoring function

**Vina is the default** in the CLI and Python API. Omit `--scoring` or pass `--scoring vina` for the standard search. Starting with v0.1.6, all 13 choices are built into the Windows, Linux and macOS bundles. Use `shoal --help` to see the options in your installed version. Names are case-sensitive.

To try another function, add `--scoring NAME` to a regular docking command or pass `scoring="NAME"` to `DockingSession`. The same choices work on OpenCL and CUDA where available. Omit `--streams` when switching scorers. CUDA streaming is specialized for rigid, single-mode Vina screens. Other scoring functions use the regular GPU docking path and can have different runtimes. Compare scores only within one scoring function.

| Value | Scoring function | Inputs |
| --- | --- | --- |
| `vina` | AutoDock Vina. This is the default. | Receptor PDBQT and box |
| `vinardo` | Vinardo (AutoDock Vina 1.2.7 radii and typing) | Receptor PDBQT and box |
| `vinardo_smina` | smina's Vinardo variant (aromatic `A` 1.9 Å and `SA` hydrophobic, smina rotor count) | Receptor PDBQT and box |
| `mvina` | mVina re-fitted Vina contact and rotor weights | Receptor PDBQT and box |
| `lin_f9` | Lin_F9 (8–12 Å `Gauss_61`/`Gauss_62` shell, `SA` acceptor, `Zn`/`Ca`/`Fe`/`Mn` metal bond and radii) | Receptor PDBQT and box |
| `ad4` | AutoDock4 | AutoGrid4 maps |
| `dkoes_scoring` | smina’s dkoes preset with charge-dependent solvation | Receptor PDBQT and box |
| `dkoes_fast` | smina’s faster dkoes preset | Receptor PDBQT and box |
| `vina_xb` | VinaXB directional halogen-bond (`Cl`/`Br`/`I` σ-hole) terms on top of Vina (rigid receptor) | Receptor PDBQT and box |
| `vinaSH` | VinaSH directional sulfur σ-hole term on top of Vina (rigid receptor) | Receptor PDBQT and box |
| `vina_xbsh` | Combined VinaXB halogen-bond and VinaSH sulfur σ-hole terms on top of Vina (rigid receptor) | Receptor PDBQT and box |
| `vina_carb` | Vina-Carb carbohydrate CHI (φ/ψ/ω) torsional energies with BFMP ring classification | Receptor PDBQT and box |
| `glycotorch` | GlycoTorch-Vina GAG-specific CHI (φ/ψ) torsional energies with Cremer-Pople ring classification | Receptor PDBQT and box |

```sh
shoal --scoring vinardo --receptor receptor.pdbqt --config box.txt --ligand ligand.pdbqt --out vinardo_out.pdbqt
shoal --scoring lin_f9 --receptor receptor.pdbqt --config box.txt --ligand ligand.pdbqt --out linf9_out.pdbqt
shoal --scoring vina_xbsh --receptor receptor.pdbqt --config box.txt --ligand ligand.pdbqt --out xbsh_out.pdbqt
shoal --scoring vina_carb --receptor receptor.pdbqt --config box.txt --ligand glycan.pdbqt --out carb_out.pdbqt
shoal --scoring ad4 --maps receptor --ligand ligand.pdbqt --out ad4_out.pdbqt
```

For `ad4`, pass the prefix of the affinity, electrostatic, and desolvation map files. In the example these include `receptor.C.map`, `receptor.e.map`, and `receptor.d.map`. The maps specify the box and grid spacing. Include maps for all atom types used in the run.

`vina_xb`, `vinaSH`, and `vina_xbsh` require a rigid receptor (they do not support `--flex`). For `vina_carb` and `glycotorch`, preserve the PDBQT atom names, residue identifiers and rotatable glycosidic bonds. Recognized linkages contribute torsion energies during candidate selection and ranking. The local gradient uses the underlying Vina terms. Ligands without recognized linkages use Vina scoring.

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

Build bundles natively for each OS and architecture. On Windows and Linux x86-64, the build includes the stream helper and needs the [C++ compiler described above](#high-throughput-screening-on-nvidia-gpus). Add `--no-cuda-host` to the build command to package conventional execution only. Activate a Python virtual environment and run the following.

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

## Compare conventional OpenCL and CUDA workers

This separate test of conventional workers used one RTX 4090, 10,000 prepared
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
