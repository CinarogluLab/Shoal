"""Directory input should always track the live files without modifying the library."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import pytest

from shoal import cli, ligand_index


@pytest.fixture
def library(tmp_path, monkeypatch):
    """Give each test a private cache and two deliberately unordered ligands."""
    monkeypatch.setenv("SHOAL_INDEX_CACHE", str(tmp_path / "cache"))
    folder = tmp_path / "ligands"
    folder.mkdir()
    for name in ("b.pdbqt", "a.pdbqt"):
        (folder / name).write_text("original")
    return folder


def test_reuse_flat_sorted_list(library, monkeypatch):
    """Match the original platform-specific glob order, including unusual names."""
    for name in ("#1.pdbqt", "X.pdbqt", "upper.PDBQT", "a b.pdbqt", "β.pdbqt", "notes.txt"):
        (library / name).touch()
    nested = library / "folder.pdbqt"
    nested.mkdir()
    (nested / "inner.pdbqt").touch()
    expected = sorted(p for p in library.glob("*.pdbqt") if p.is_file())
    before = set(library.iterdir())
    assert ligand_index.directory_ligands(library) == expected
    cache = ligand_index._index_path(library)
    assert json.loads(cache.read_bytes()) == [p.name for p in expected]
    assert set(library.iterdir()) == before
    monkeypatch.setattr(ligand_index, "_publish", lambda *_: pytest.fail("Rewrote a valid index"))
    monkeypatch.chdir(library.parent)
    (library / "a.pdbqt").write_text("changed")
    relative = ligand_index.directory_ligands(Path("ligands"))
    assert relative == [p.relative_to(library.parent) for p in expected]
    assert (Path("ligands") / "a.pdbqt") in relative
    assert next(p for p in relative if p.name == "a.pdbqt").read_text() == "changed"


def test_refresh_even_if_timestamp_unchanged(library):
    """Detect a rename, removal and addition even with coarse directory timestamps."""
    timestamp = library.stat().st_mtime_ns
    ligand_index.directory_ligands(library)
    cache = ligand_index._index_path(library)
    (library / "a.pdbqt").rename(library / "c.pdbqt")
    os.utime(library, ns=(timestamp, timestamp))
    assert ligand_index.directory_ligands(library) == [library / "b.pdbqt", library / "c.pdbqt"]
    assert json.loads(cache.read_bytes()) == ["b.pdbqt", "c.pdbqt"]
    (library / "c.pdbqt").unlink()
    assert ligand_index.directory_ligands(library) == [library / "b.pdbqt"]
    (library / "a.pdbqt").touch()
    assert ligand_index.directory_ligands(library) == [library / "a.pdbqt", library / "b.pdbqt"]
    for p in library.iterdir():
        p.unlink()
    with pytest.raises(ValueError, match="No PDBQT"):
        ligand_index.directory_ligands(library)


@pytest.mark.parametrize("bad", [
    b"partial", b'["../other.pdbqt","b.pdbqt"]', b'["b.pdbqt","b.pdbqt"]',
    b'["b.pdbqt","a.pdbqt"]', b'[[],{}]', b'\xff',
])
def test_corrupt_or_stale_cache(library, bad):
    """Never rely on cached names or order without checking the live library."""
    expected = ligand_index.directory_ligands(library)
    cache = ligand_index._index_path(library)
    cache.write_bytes(bad)
    assert ligand_index.directory_ligands(library) == expected
    assert json.loads(cache.read_bytes()) == ["a.pdbqt", "b.pdbqt"]


def test_unwritable_cache(library):
    """A worker without cache storage can still discover all ligands."""
    ligand_index._index_path(library).parent.touch()
    assert ligand_index.directory_ligands(library) == [library / "a.pdbqt", library / "b.pdbqt"]


def test_concurrent_initialization(library):
    """Simultaneous first runs leave a complete index and no temporary files."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(ligand_index.directory_ligands, [library] * 8))
    assert all(paths == [library / "a.pdbqt", library / "b.pdbqt"] for paths in results)
    cache = ligand_index._index_path(library)
    assert json.loads(cache.read_bytes()) == ["a.pdbqt", "b.pdbqt"]
    assert list(cache.parent.iterdir()) == [cache]


def test_mixed_inputs_preserve_order_and_checks(library, tmp_path):
    """Validate manual additions independently and preserve explicit index order."""
    manual = tmp_path / "manual.txt"
    manual.write_text("z.pdbqt\ny.pdbqt\n")
    args = cli._parser().parse_args(["--ligand", str(tmp_path / "other.pdbqt"),
                                    "--ligand-dir", str(library), "--ligand-index", str(manual),
                                    "--out-dir", str(tmp_path / "poses")])
    assert [p.name for p in cli._ligand_paths(args)] == [
        "other.pdbqt", "a.pdbqt", "b.pdbqt", "z.pdbqt", "y.pdbqt"]
    with pytest.raises(ValueError, match="other.pdbqt"):
        cli._plan_outputs(args, None)
    assert not args.out_dir.exists()


def test_cannot_output_to_input_directory(library):
    """Prevent poses becoming new ligands on subsequent runs."""
    args = cli._parser().parse_args(["--ligand-dir", str(library),
                                    "--out-dir", str(library / ".." / library.name)])
    with pytest.raises(ValueError, match="separate"):
        cli._plan_outputs(args, None, prefetch=lambda _: None)
