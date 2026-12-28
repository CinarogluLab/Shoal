"""Build the optional CPU-only Shoal host library from this checkout.

Use GCC 11+ on Linux x86-64 or MSVC and the Windows SDK on Windows x64.
No CUDA toolkit, GPU or Python development headers are needed.
"""

import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


NATIVE = Path(__file__).resolve().parents[1] / "native"
BUILD = NATIVE / "build"
LIBRARY = BUILD / ("shoal_cuda_host.dll" if sys.platform == "win32" else "shoal_cuda_host.so")


def compiler_environment():
    """Find an x64 MSVC compiler without changing the caller's environment."""
    if shutil.which("cl.exe") and os.environ.get("VSCMD_ARG_TGT_ARCH", "x64") == "x64":
        return os.environ.copy()
    installer = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio" / "Installer"
    vswhere = installer / "vswhere.exe"
    if vswhere.is_file():
        root = subprocess.check_output([
            str(vswhere), "-latest", "-products", "*", "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
            "-utf8",
        ], encoding="utf-8-sig").strip()
        tools = Path(root) / "VC" / "Auxiliary" / "Build"
        if root and (tools / "vcvars64.bat").is_file():
            # Keep paths (including spaces) out of the command interpreter.
            variables = subprocess.check_output(
                [os.environ["COMSPEC"], "/d", "/u", "/c", "call vcvars64.bat >nul && set"],
                cwd=tools, encoding="utf-16-le",
            )
            return dict(line.split("=", 1) for line in variables.splitlines()
                        if "=" in line and not line.startswith("="))
    raise SystemExit("Install MSVC with the C++ workload or use an x64 developer prompt.")


def main():
    """Compile the reader, geometry and exclusive writers into one private library."""
    if (sys.platform not in ("win32", "linux") or sys.maxsize <= 2**32
            or platform.machine().lower() not in ("amd64", "x86_64")):
        raise SystemExit("This optional build requires Windows or Linux x86-64 Python.")
    BUILD.mkdir(parents=True, exist_ok=True)
    sources = [NATIVE / name for name in ("geometry.cpp", "parse.cpp", "host.cpp", "bulk.cpp")]
    if sys.platform == "linux":
        compiler = shutil.which(os.environ.get("CXX", "g++"))
        if not compiler:
            raise SystemExit("Install g++ 11 or newer, or set CXX to the compiler path.")
        # Floating std::from_chars needs libstdc++ 11+. Keep separate rounding
        # of products and sums at the topology and torsion cutoffs.
        subprocess.run([
            compiler, "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off",
            "-fPIC", "-fvisibility=hidden", "-Wall", "-Wextra", "-shared", "-Wl,-z,defs",
            *map(str, sources), "-o", LIBRARY.name,
        ], cwd=BUILD, check=True)
    else:
        env = compiler_environment()
        # CreateProcess searches the parent PATH before installing the child env.
        path = next(value for key, value in env.items() if key.upper() == "PATH")
        compiler = shutil.which("cl.exe", path=path)
        if not compiler:
            raise SystemExit("Could not find the x64 MSVC compiler.")
        subprocess.run([
            compiler, "/nologo", "/O2", "/fp:precise", "/W4", "/LD", "/std:c++17", "/EHsc", "/MT",
            *map(str, sources), "/link", f"/OUT:{LIBRARY.name}",
        ], cwd=BUILD, env=env, check=True)
    print(LIBRARY)


if __name__ == "__main__":
    main()
