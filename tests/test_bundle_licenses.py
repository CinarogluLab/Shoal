"""Guard the release policy independently of a GPU or a PyInstaller build."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.bundle_licenses import EXCLUDE, NATIVE_NOTICES, ROOT, check_payload


class ReleaseNoticeTests(TestCase):
    """Keep release dependencies separate from optional runtimes and tooling."""

    def test_allowed_host_and_forbidden_runtime(self):
        """Permit Shoal's host helper and kernels and reject disallowed libraries."""
        with TemporaryDirectory() as directory:
            bundle = Path(directory)
            native = bundle / "_internal" / "native"
            native.mkdir(parents=True)
            for filename in ("shoal_cuda_host.so", "shoal_cuda_host.dll", "cuda_vectors.cuh"):
                (native / filename).touch()
            check_payload(bundle)
            for filename in ("libreadline.so.8", "readline.cpython-312-darwin.so",
                             "libhistory.8.3.dylib", "libquadmath.0.dylib", "libgfortran.so.5",
                             "libnvrtc.so.12", "nvrtc64_120_0.dll", "nvcuda.dll",
                             "libcuda.so.1", "libcudart.so.12", "cudart64_12.dll",
                             "cuda_bindings-12.9.6.dist-info", "pytest", "_pytest"):
                with self.subTest(filename=filename):
                    path = native / filename
                    path.touch()
                    with self.assertRaisesRegex(RuntimeError, "Unexpected payload"):
                        check_payload(bundle)
                    path.unlink()

    def test_source_notices(self):
        """Verify the static notices needed by a fresh source checkout."""
        for filename in NATIVE_NOTICES:
            self.assertGreater((ROOT / "licenses" / filename).stat().st_size, 800)
        for name in ("CUDA-EXCEPTION.txt", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            self.assertTrue((ROOT / name).is_file())
        self.assertTrue({"readline", "pytest", "_pytest", "cuda"}.issubset(EXCLUDE))
