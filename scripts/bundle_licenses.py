"""Create and check the offline notices for a native Shoal distribution."""

from importlib import metadata
from pathlib import Path
import json
import platform
import re
import shutil
import sys
import sysconfig


ROOT = Path(__file__).resolve().parents[1]
# Keep tests and interactive shells out of PyInstaller's optional import graph.
EXCLUDE = ("cuda", "nvidia", "pytest", "_pytest", "readline", "tkinter",
           "IPython", "setuptools", "curses", "_curses", "pydoc_data")
MODULE_DISTS = {
    "pyopencl": "pyopencl", "numpy": "numpy", "pytools": "pytools",
    "platformdirs": "platformdirs", "typing_extensions": "typing_extensions",
    "siphash24": "siphash24", "packaging": "packaging", "mako": "Mako",
    "markupsafe": "MarkupSafe", "colorama": "colorama",
}
NATIVE_NOTICES = ("Python.txt", "OpenSSL.txt", "Apache-2.0.txt", "native.txt")


def frozen_modules(executable):
    """Inspect the frozen module list without running the executable."""
    from PyInstaller.archive.readers import CArchiveReader

    exe = CArchiveReader(str(executable))
    pyz, = (key for key in exe.toc if key.endswith(".pyz"))
    archive = exe.open_embedded_archive(pyz)
    return {name.partition(".")[0] for name in archive.toc}


def copy_distribution(name, destination):
    """Collect every wheel license, including nested NumPy component notices."""
    dist = metadata.distribution(name)
    out = destination / name
    out.mkdir(exist_ok=True)
    count = 0
    for f in dist.files or ():
        if not f.parts[0].endswith(".dist-info"):
            continue
        if "licenses" not in f.parts and not f.name.lower().startswith(
                ("license", "copying", "notice", "authors", "copyright")):
            continue
        path = out.joinpath(*f.parts[1:])
        if not path.resolve().is_relative_to(out.resolve()):
            raise ValueError(f"Unsafe notice path in {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dist.locate_file(f), path)
        count += 1
    if name == "siphash24":
        # The wheel declares a choice of Apache-2.0 or LGPL-2.1-or-later
        # in METADATA, but supplies no separate license file.
        if "Apache-2.0" not in dist.metadata.get("License-Expression", ""):
            raise ValueError("Recheck the siphash24 license before distribution")
        (out / "METADATA").write_text(dist.read_text("METADATA"), encoding="utf-8")
        shutil.copyfile(ROOT / "licenses/Apache-2.0.txt", out / "LICENSE")
    elif not count:
        raise RuntimeError(f"No license found for {name} {dist.version}")
    return dist.version


def check_payload(bundle):
    """Reject unexpected copyleft libraries, test packages and NVIDIA runtimes."""
    forbidden = re.compile(
        r"^(?:lib)?(?:readline|history|quadmath|gfortran|nvrtc|nvcuda|nvidia|"
        r"cuda(?:$|[.-]|rt(?:64)?[_.-]|_bindings|_pathfinder)|"
        r"stdc\+\+|gcc_s|ocl_icd_wrapper_apple|_?pytest(?:[.-]|$))", re.I)
    bad = [str(p.relative_to(bundle)) for p in (bundle / "_internal").rglob("*")
           if forbidden.match(p.name)]
    if bad:
        raise RuntimeError(f"Unexpected payload, check licensing before distribution: {bad}")


def prepare_bundle(bundle, executable, version):
    """Ship matching license texts and a machine-readable runtime inventory."""
    check_payload(bundle)
    modules = frozen_modules(bundle / executable)
    blocked = modules.intersection(EXCLUDE)
    if blocked:
        raise RuntimeError(f"Unexpected frozen imports: {sorted(blocked)}")
    unknown = modules - sys.stdlib_module_names - MODULE_DISTS.keys() - {"shoal"}
    unknown = {n for n in unknown if not n.startswith("_sysconfigdata_")}
    if unknown:
        raise RuntimeError(f"Review new frozen dependencies and their licenses: {sorted(unknown)}")
    out = bundle / "licenses"
    out.mkdir(exist_ok=True)
    for file in NATIVE_NOTICES:
        shutil.copyfile(ROOT / "licenses" / file, out / file)
    # Some Python builds supply an expanded platform-specific license.
    for path in (Path(sys.base_prefix) / "LICENSE.txt",
                 Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"):
        if path.is_file():
            shutil.copyfile(path, out / "Python-distribution.txt")
            break
    shutil.copyfile(ROOT / "THIRD_PARTY_NOTICES.md", bundle / "THIRD_PARTY_NOTICES.md")
    required = {"numpy", "pyopencl", "pytools", "platformdirs", "typing_extensions",
                "siphash24", "pyinstaller"}
    required.update(MODULE_DISTS[m] for m in modules if m in MODULE_DISTS)
    packages = {name: copy_distribution(name, out) for name in sorted(required)}
    inventory = {
        "shoal": version, "license": "GPL-3.0-only", "permission": "CUDA-EXCEPTION.txt",
        "source": f"https://github.com/QuantumAI4Bio/Shoal/releases/tag/v{version}",
        "python": platform.python_version(), "packages": packages,
        "frozen_modules": sorted(modules),
        "native_files": sorted(p.relative_to(bundle).as_posix()
                               for p in (bundle / "_internal").rglob("*")
                               if p.is_file() and re.search(r"\.(dll|so|dylib|pyd)(\.|$)", p.name, re.I)),
    }
    (out / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
