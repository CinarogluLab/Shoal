"""Build and verify the corresponding source from the repository root."""

from pathlib import Path
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    """Keep the archive independent of the caller's working directory."""
    return subprocess.check_output(["git", "-c", "core.autocrlf=false", *args], cwd=ROOT)


def verify(path, revision, prefix):
    """Check the archive commit and every tracked file before publication."""
    entries = git("ls-tree", "-rz", "--name-only", revision).decode().split("\0")
    expected = {prefix + name for name in entries if name}
    with tarfile.open(path, "r:gz") as archive:
        if archive.pax_headers.get("comment") != revision:
            raise ValueError("Source archive commit does not match checkout")
        files = [member for member in archive if not member.isdir()]
        if not expected or {m.name for m in files} != expected or len(files) != len(expected):
            raise ValueError("Source archive does not contain the full tracked tree")
        for member in files:
            name = member.name.removeprefix(prefix)
            if not member.isfile() or archive.extractfile(member).read() != git("show", f"{revision}:{name}"):
                raise ValueError(f"Incorrect source file in archive: {name}")
    print(f"Verified {len(files)} source files at {revision}")


def main():
    """Write a versioned release asset into the current output directory."""
    sys.path.insert(0, str(ROOT))
    from shoal import __version__

    tag = f"v{__version__}"
    revision = git("rev-parse", "HEAD").decode().strip()
    prefix = f"Shoal-{tag}/"
    path = Path.cwd() / f"shoal-source-{tag}.tar.gz"
    git("archive", "--format=tar.gz", f"--prefix={prefix}", "-o", str(path), revision)
    verify(path, revision, prefix)


if __name__ == "__main__":
    main()
