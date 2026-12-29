"""Bundle the CLI for the OS and architecture running this script.

Install this project and PyInstaller in the build environment first. The target
machine needs a compatible GPU driver. The bundle ships kernel sources for runtime
compilation. Windows and Linux users can install the optional CUDA runtime
with the bundled executable.

Build on each target OS and architecture. On macOS, build in a conda-forge
environment with ocl_icd_wrapper_apple to bundle the Apple OpenCL bridge.
"""

import argparse
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}
APPLE_BRIDGE = "libocl_icd_wrapper_apple.dylib"


def main():
    """Build the current platform's executable and optionally archive its directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "native")
    parser.add_argument("--archive", action="store_true", help="also create a zip or tar.gz release archive")
    parser.add_argument("--no-cuda-host", action="store_true",
                        help="skip compiling the streaming helper on Windows and Linux x86-64")
    args = parser.parse_args()
    system = SYSTEMS.get(platform.system())
    if system is None:
        parser.error(f"Unsupported build OS {platform.system()}")
    try:
        from PyInstaller.__main__ import run
        from PyInstaller.utils.hooks import collect_delvewheel_libs_directory
    except ImportError:
        parser.error("Install PyInstaller into this project's build environment first.")

    machine = platform.machine().lower()
    architecture = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    target = args.output_root.resolve() / f"{system}-{architecture}"
    target.mkdir(parents=True, exist_ok=True)
    entry = ROOT / "scripts" / "shoal_launcher.py"
    wheel_data, wheel_libraries = collect_delvewheel_libs_directory("pyopencl")
    apple_bridge = Path(sys.prefix) / "lib" / APPLE_BRIDGE
    if system == "macos" and not apple_bridge.is_file():
        parser.error("Build in a conda-forge environment with ocl_icd_wrapper_apple installed.")

    # Bundle the matching host ABI for stream scheduling, without shipping CUDA.
    host = None
    if system in ("windows", "linux") and architecture == "x86_64" and not args.no_cuda_host:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_cuda_host.py")], check=True)
        filename = "shoal_cuda_host.dll" if system == "windows" else "shoal_cuda_host.so"
        host = ROOT / "native" / "build" / filename

    # Keep the generated spec and intermediate files out of the release bundle.
    with tempfile.TemporaryDirectory(prefix=".build-", dir=target) as build:
        options = [
            "--onedir", "--noconfirm", "--name", "shoal", "--paths", str(ROOT),
            "--distpath", str(target), "--workpath", str(Path(build) / "work"),
            "--specpath", build, "--add-data", f"{ROOT / 'shoal' / 'docking.cl'}:shoal",
            "--add-data", f"{ROOT / 'shoal' / 'cuda_vectors.cuh'}:shoal",
            "--add-data", f"{ROOT / 'shoal' / 'survivors.cuh'}:shoal",
            "--add-data", f"{ROOT / 'shoal' / 'stream_refine.cuh'}:shoal",
            "--add-data", f"{ROOT / 'shoal' / 'receptor_bonds.cuh'}:shoal",
            "--add-data", f"{ROOT / 'shoal' / 'receptor_tiles.cuh'}:shoal",
            "--collect-all", "pyopencl", "--exclude-module", "cuda",
        ]
        if host is not None:
            options.extend(("--add-binary", f"{host}:native/build"))
        # Windows OpenCL wheels use a sibling directory for their DLLs. Preserve
        # that layout so PyOpenCL can discover the DLLs when imported.
        for flag, files in (("--add-data", wheel_data), ("--add-binary", wheel_libraries)):
            for source, destination in files:
                options.extend((flag, f"{source}:{destination}"))
        if system == "linux":
            # The optional CUDA packages load ctypes.util from the external runtime.
            options.extend(("--hidden-import", "ctypes.util"))
        if system == "macos":
            options.extend(("--add-binary", f"{apple_bridge}:."))
        run([*options, str(entry)])

    bundle = target / "shoal"
    if host is not None and not (bundle / "_internal" / "native" / "build" / host.name).is_file():
        raise RuntimeError("Missing CUDA streaming helper in native bundle")
    # The help and version commands do not load the runtime-compiled GPU sources.
    for kernel in ("docking.cl", "cuda_vectors.cuh", "survivors.cuh", "stream_refine.cuh",
                   "receptor_bonds.cuh", "receptor_tiles.cuh"):
        if (bundle / "_internal" / "shoal" / kernel).read_bytes() != (ROOT / "shoal" / kernel).read_bytes():
            raise RuntimeError(f"Incorrect GPU kernel in native bundle: {kernel}")
    executable = "shoal.exe" if system == "windows" else "shoal"
    for name in ("README.md", "LICENSE"):
        shutil.copyfile(ROOT / name, bundle / name)
    # Keep the setup and tuning guides linked from the README available offline.
    (bundle / "docs").mkdir(exist_ok=True)
    for guide in ("stream-tuning.md", "linux-streams.md", "development.md",
                  "throughput.md", "cuda-refinement.md"):
        shutil.copyfile(ROOT / "docs" / guide, bundle / "docs" / guide)
    shutil.copytree(ROOT / "examples", bundle / "examples",
                    ignore=shutil.ignore_patterns("__pycache__", "*_docked.pdbqt", "*_out.pdbqt"))
    if system == "macos":
        shutil.copyfile(ROOT / "licenses" / "ocl_icd_wrapper_apple.txt",
                        bundle / "LICENSE-Apple-OpenCL-bridge.txt")
    # Check the actual frozen CLI against this checkout, even on GPU-free runners.
    sys.path.insert(0, str(ROOT))
    from shoal import __version__
    from shoal.engine import SCORING_FUNCTIONS
    help_text = subprocess.check_output([str(bundle / executable), "--help"], text=True)
    if "{" + ",".join(SCORING_FUNCTIONS) + "}" not in "".join(help_text.split()):
        raise RuntimeError("The frozen CLI is missing scoring choices")
    tuner = subprocess.check_output([str(bundle / executable), "autotune", "--help"], text=True)
    version = subprocess.check_output([str(bundle / executable), "--version"], text=True).strip()
    if __version__ not in version.split():
        raise RuntimeError(f"Expected Shoal {__version__}, found {version}")
    if ("--resume" not in help_text or "--throughput" not in help_text
            or "--throughput" not in tuner or "--stream-counts" not in tuner):
        raise RuntimeError("The frozen CLI is missing throughput or stream tuning options")
    print(version)
    print(bundle / executable)
    if args.archive:
        path = target.parent / f"shoal-{system}-{architecture}"
        print(shutil.make_archive(str(path), "zip" if system == "windows" else "gztar",
                                  root_dir=target, base_dir=bundle.name))


if __name__ == "__main__":
    main()
