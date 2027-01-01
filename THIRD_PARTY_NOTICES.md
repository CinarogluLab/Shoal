# Native distribution notices

Shoal is available under [GNU GPLv3](LICENSE) with an [additional permission for CUDA linking](CUDA-EXCEPTION.txt). The third-party components below retain their own terms. The native bundle includes these notices for the applicable platform. Some notices also cover components provided by other platforms.

## Source and build instructions

Download the source archive for the same version from [Shoal releases](https://github.com/QuantumAI4Bio/Shoal/releases). Each release starting with v1.4.1 includes a source archive with the Python code, native C++ sources, GPU kernels, build scripts, tests and release workflow. Follow [Package an executable](README.md#package-an-executable) in the README. In a native bundle, see `licenses/inventory.json` for the matching release URL, Python and package versions and native file list.

## Python and numerical libraries

- CPython and its standard library are frozen without source modifications. See `licenses/Python.txt` and, where supplied, `licenses/Python-distribution.txt`. [CPython source](https://github.com/python/cpython).
- Installed package notices are copied to `licenses/<package>/`. The upstream sources for those versions are available on [PyPI](https://pypi.org/). NumPy's wheel notices cover its numerical libraries, including OpenBLAS, LAPACK and GCC runtime components where present. The GCC runtime exception accompanies those components. macOS release builds use Apple's Accelerate framework.
- PyInstaller's bootloader is used unmodified under its distribution exception. See `licenses/pyinstaller/` and [PyInstaller source](https://github.com/pyinstaller/pyinstaller).
- The siphash24 dependency is used under its Apache 2.0 option. Its metadata and license are in `licenses/siphash24/`.

## Native libraries

- OpenSSL 3 is distributed under Apache 2.0. See `licenses/OpenSSL.txt` for the authors and license. The Apache 2.0 terms in `licenses/Apache-2.0.txt` also apply to the Khronos OpenCL ICD loader where supplied. The Apple OpenCL framework is provided by macOS.
- See `licenses/native.txt` for bzip2, Expat, libffi, zlib, libuuid and ncurses notices. SQLite is in the [public domain](https://sqlite.org/copyright.html). The liblzma component of [XZ Utils](https://tukaani.org/xz/) is public domain in older releases or distributed under the Zero-Clause BSD license.
- Where present, the Microsoft Visual C++ and Universal C runtime files are Microsoft redistributables. Microsoft retains its rights. See [Microsoft's distribution terms and list of redistributable files](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution).
- The [example inputs and their provenance](examples/README.md#input-provenance) are provided under the [AutoDock Vina tutorial license](examples/AutoDock-Vina-LICENSE.txt).

## Optional NVIDIA components

NVIDIA drivers, CUDA Python bindings and NVRTC are separate from the release archive. On Windows and Linux x86-64, `install-cuda` retrieves the pinned upstream wheels directly from PyPI and verifies their digests. Review the [CUDA Python license](https://github.com/NVIDIA/cuda-python/blob/v12.9.6/cuda_bindings/LICENSE) and [CUDA Toolkit agreement](https://docs.nvidia.com/cuda/archive/12.9.1/eula/index.html) before installing. The installer preserves each wheel's metadata and license under `cuda-runtime/`. Keep this directory out of redistributed Shoal bundles. Install it separately on each destination system.
