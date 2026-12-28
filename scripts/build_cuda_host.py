"""Build the optional Windows x64 host DLL for a Shoal source checkout.

Run `python scripts/build_cuda_host.py` with the MSVC C++ build tools and a
Windows SDK installed. The compiler is located via vswhere or an active x64
developer prompt. No CUDA toolkit, GPU or Python development headers are used.
The DLL and all intermediate files stay in the ignored native/build directory.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys


NATIVE = Path(__file__).resolve().parents[1] / "native"
BUILD = NATIVE / "build"
DLL = BUILD / "shoal_cuda_host.dll"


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
    """Compile the reader, geometry and exclusive writers into one private DLL."""
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        raise SystemExit("This optional build requires 64-bit Windows Python.")
    env = compiler_environment()
    # CreateProcess searches the parent PATH before installing the child env.
    path = next(value for key, value in env.items() if key.upper() == "PATH")
    compiler = shutil.which("cl.exe", path=path)
    if not compiler:
        raise SystemExit("Could not find the x64 MSVC compiler.")
    BUILD.mkdir(parents=True, exist_ok=True)
    sources = [NATIVE / name for name in ("geometry.cpp", "parse.cpp", "host.cpp", "bulk.cpp")]
    subprocess.run([
        compiler, "/nologo", "/O2", "/fp:precise", "/W4", "/LD", "/std:c++17", "/EHsc", "/MT",
        *map(str, sources), "/link", f"/OUT:{DLL.name}",
    ], cwd=BUILD, env=env, check=True)
    print(DLL)


if __name__ == "__main__":
    main()
