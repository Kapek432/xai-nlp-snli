"""XAI archives are streamed, hash-bound and refuse unsafe paths or conflicting restore."""

import json
from zipfile import ZipFile

import pytest


def test_archive_round_trip_preserves_original_sources_and_rejects_corruption(tmp_path):
    from common.archives import extract_verified, verified_archive, write_archive

    root = tmp_path / "project"
    root.mkdir()
    (root / "code.py").write_text("source")
    (root / "weights.bin").write_bytes(b"weights" * 1024)
    archive = tmp_path / "data.zip"
    write_archive(
        root, archive, [root / "code.py", root / "weights.bin"], "manifest.json", {"kind": "input"}
    )
    with verified_archive(archive, "manifest.json") as (z, m):
        assert m["kind"] == "input" and len(m["files"]) == 2
    destination = tmp_path / "restore"
    extract_verified(archive, "manifest.json", destination)
    assert (destination / "weights.bin").read_bytes() == (root / "weights.bin").read_bytes()
    with pytest.raises(FileExistsError):
        write_archive(root, archive, [root / "code.py"], "manifest.json", {"kind": "input"})
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
    broken = tmp_path / "broken.zip"
    with ZipFile(broken, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        z.writestr("code.py", "changed")
        z.writestr("weights.bin", (root / "weights.bin").read_bytes())
    with pytest.raises(ValueError, match="SHA|checksum"):
        extract_verified(broken, "manifest.json", tmp_path / "bad")
    assert not (tmp_path / "bad/code.py").exists()


@pytest.mark.parametrize(
    "name", ["../outside", "/absolute", "folder/../outside", "a\\b", "payload"]
)
def test_writer_refuses_unsafe_manifest_names(tmp_path, name):
    from common.archives import write_archive

    (tmp_path / "payload").write_text("ok")
    with pytest.raises(ValueError):
        write_archive(
            tmp_path, tmp_path / "out.zip", [tmp_path / "payload"], name, {"kind": "input"}
        )


def test_restore_refuses_existing_conflicts_and_symlink_parents(tmp_path):
    from common.archives import extract_verified, write_archive

    root = tmp_path / "source"
    root.mkdir()
    (root / "sub").mkdir()
    (root / "sub/file").write_text("new")
    archive = tmp_path / "a.zip"
    write_archive(root, archive, [root / "sub/file"], "manifest.json", {"kind": "input"})
    dest = tmp_path / "dest"
    (dest / "sub").mkdir(parents=True)
    (dest / "sub/file").write_text("old")
    with pytest.raises(ValueError, match="conflict"):
        extract_verified(archive, "manifest.json", dest)
    assert (dest / "sub/file").read_text() == "old"
    other = tmp_path / "other"
    other.mkdir()
    symlink = tmp_path / "symlink"
    symlink.mkdir()
    (symlink / "sub").symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink|outside"):
        extract_verified(archive, "manifest.json", symlink)
    assert not list(other.iterdir())
