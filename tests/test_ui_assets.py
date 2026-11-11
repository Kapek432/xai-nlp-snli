"""Portable UI assets retain paths and reject unsafe or incompatible imports."""

import shutil
from zipfile import ZipFile

import pytest
import yaml

from api.settings import METRIC_FILES
from common.archives import write_archive
from common.ui_assets import MANIFEST, WEB_EXPORTS, collect_assets, export_assets, import_assets


def project(root):
    config = {
        "paths": {"results": "results"},
        "app": {
            "models": [
                {"id": "lr", "family": "tfidf", "path": "models/lr.joblib"},
                {"id": "bert", "family": "distilbert", "path": "results/train/checkpoint"},
            ],
            "figures": [{"name": "confusion.png"}],
        },
    }
    (root / "configs").mkdir(parents=True)
    (root / "configs/config.yaml").write_text(yaml.safe_dump(config))
    files = {
        "models/lr.joblib": b"weights",
        "results/train/checkpoint/model.safetensors": b"transformer weights",
        "results/train/checkpoint/config.json": b"{}",
        "results/train/checkpoint/tokenizer.json": b"{}",
        "results/train/checkpoint/xai_wrapper.json": b"{}",
        **{f"results/{name}": b"accuracy\n0.9\n" for name in METRIC_FILES},
        "results/figures/confusion.png": b"image",
        "web/public/agh-logo.jpg": b"logo",
        **{f"web/public/{name}": b"{}" for name in WEB_EXPORTS},
    }
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return files


def receiver(source, destination):
    (destination / "configs").mkdir(parents=True)
    shutil.copyfile(source / "configs/config.yaml", destination / "configs/config.yaml")


def test_roundtrip_and_idempotent_resume(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    files = project(source)
    (source / ".env").write_text("secret")
    (source / "results/huge-backup.zip").write_bytes(b"backup")
    (source / "web/public/script.js").write_text("code")
    archive = tmp_path / "assets.zip"
    export_assets(source, archive)
    with ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == set(files) | {MANIFEST}
    receiver(source, target)
    result = import_assets(target, archive)
    assert result["written"] == len(files)
    assert all((target / name).read_bytes() == value for name, value in files.items())
    assert import_assets(target, archive)["written"] == 0


def test_conflicts_preflight_and_explicit_replace(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    project(source)
    archive = tmp_path / "assets.zip"
    export_assets(source, archive)
    receiver(source, target)
    (target / "web/public").mkdir(parents=True)
    (target / "web/public/agh-logo.jpg").write_bytes(b"old")
    with pytest.raises(ValueError, match="--replace"):
        import_assets(target, archive)
    assert not (target / "models").exists()
    import_assets(target, archive, replace=True)
    assert (target / "web/public/agh-logo.jpg").read_bytes() == b"logo"


def test_incompatible_catalog_is_rejected(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    project(source)
    archive = tmp_path / "assets.zip"
    export_assets(source, archive)
    receiver(source, target)
    config = target / "configs/config.yaml"
    config.write_text(config.read_text().replace("models/lr.joblib", "models/other.joblib"))
    with pytest.raises(ValueError, match="configuration"):
        import_assets(target, archive)
    assert not (target / "models").exists()


@pytest.mark.parametrize("failure", ["code", "missing", "checksum", "symlink"])
def test_invalid_bundle_or_destination_cannot_partially_import(tmp_path, failure):
    source, target = tmp_path / "source", tmp_path / "target"
    project(source)
    layout, sources = collect_assets(source)
    if failure == "code":
        bad = source / "web/public/hack.py"
        bad.write_text("code")
        sources.append(bad)
    if failure == "missing":
        sources = [p for p in sources if p.name != WEB_EXPORTS[0]]
    archive = tmp_path / "assets.zip"
    write_archive(source, archive, sources, MANIFEST, {"kind": "xai-ui-assets", "catalog": layout})
    receiver(source, target)
    if failure == "checksum":
        with ZipFile(archive, "a") as bundle:
            bundle.writestr("unlisted.txt", "changed archive")
    if failure == "symlink":
        outside = tmp_path / "outside"
        outside.mkdir()
        (target / "models").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        import_assets(target, archive, replace=True)
    assert not (target / "results").exists()


def test_missing_weights_cannot_be_exported(tmp_path):
    root = tmp_path / "source"
    project(root)
    (root / "results/train/checkpoint/model.safetensors").unlink()
    with pytest.raises(ValueError, match="Missing model weights"):
        export_assets(root, tmp_path / "assets.zip")
    assert not (tmp_path / "assets.zip").exists()


def test_interrupted_copy_can_resume(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "target"
    files = project(source)
    archive = tmp_path / "assets.zip"
    export_assets(source, archive)
    receiver(source, target)
    copy = shutil.copyfileobj
    calls = 0

    def interrupt_second_copy(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated interruption")
        return copy(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfileobj", interrupt_second_copy)
        with pytest.raises(OSError, match="simulated interruption"):
            import_assets(target, archive)
    result = import_assets(target, archive)
    assert result["written"] == len(files) - 1
    assert not list(target.rglob(".ui-import-*"))
    assert all((target / name).read_bytes() == value for name, value in files.items())


def test_project_path_can_use_a_parent_directory_alias(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    project(source)
    archive = tmp_path / "assets.zip"
    export_assets(source, archive)
    receiver(source, target)
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    assert import_assets(alias, archive)["models"] == 2
