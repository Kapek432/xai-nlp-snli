"""Portable manifests, independent roots, tamper detection and explicit CPU diagnostics."""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from common.archives import extract_verified, verified_archive
from common.config import PROJECT_ROOT
from common.runs import fingerprint_files
from neural.bilstm_bundle import MANIFEST, build_input, pilot_jobs, verify_input
from neural.bilstm_cuda_pilot import pilot_one


@pytest.fixture
def source_project(tmp_path):
    root = tmp_path / "source"
    for folder in ("common", "data_io", "neural", "scripts"):
        (root / folder).mkdir(parents=True)
        for path in (PROJECT_ROOT / folder).glob("*.py"):
            shutil.copy2(path, root / folder / path.name)
    for name in ("pyproject.toml", "uv.lock", "README.md", "configs/bilstm_variants.yaml"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / name, path)
    config = yaml.safe_load((root / "configs/bilstm_variants.yaml").read_text())
    config["bilstm_variants"]["defaults"]["min_freq"] = 1
    (root / "configs/bilstm_variants.yaml").write_text(yaml.safe_dump(config))
    data = root / "data/processed/sst2"
    data.mkdir(parents=True)
    for split in ("train", "val", "test"):
        pd.DataFrame({"text": [f"{split} good", f"{split} bad"], "label": [1, 0]}).to_parquet(
            data / f"{split}.parquet"
        )
    (data / "summary.json").write_text(json.dumps({"task": "sst2"}))
    for name, kind in (("glove_en_300", "glove"), ("fasttext_en_300", "fasttext")):
        compact = root / "data/large/embeddings/compact" / f"{name}.vec"
        compact.parent.mkdir(parents=True, exist_ok=True)
        vector = " ".join(["0.1"] * 300)
        compact.write_text(
            ("2 300\n" if kind == "fasttext" else "") + f"good {vector}\nbad {vector}\n"
        )
        manifest = root / "results/large/embedding_sources" / f"{name}.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        info = fingerprint_files([compact], compact.parent)[compact.name]
        manifest.write_text(
            json.dumps(
                dict(
                    kind=kind,
                    path=str(compact),
                    source="fixture",
                    version="fixture-v1",
                    language="en",
                    sha256=info["sha256"],
                )
            )
        )
        report = {
            "source_manifest": str(manifest),
            "min_freq": 1,
            "upstream": {"source": "fixture"},
            "data_fingerprints": fingerprint_files(list(data.glob("*")), root),
            "source_fingerprints": fingerprint_files([root / "neural/vocab.py"], root),
            "extraction": {
                "derived_fingerprint": info,
                "archive_fingerprint": {"sha256": "a" * 64},
                "uncompressed_sha256": "b" * 64,
                "filter": "train only",
            },
        }
        (root / "results" / f"{name}_preparation.json").write_text(json.dumps(report))
    return root


def test_portable_roundtrip_rewrites_paths_and_verifies_every_file(source_project, tmp_path):
    output = tmp_path / "input.zip"
    before = fingerprint_files(list(source_project.rglob("*.json")), source_project)
    manifest = build_input(source_project, output, ["sst2"])
    with verified_archive(output, MANIFEST) as (_, checked):
        assert checked == manifest
    destination = tmp_path / "different-root"
    extract_verified(output, MANIFEST, destination)
    assert verify_input(destination) == manifest
    assert len(manifest["pilot_jobs"]) == 3
    for path in (destination / "resources/embeddings").glob("*.json"):
        value = json.loads(path.read_text())
        if "path" in value:
            assert not Path(value["path"]).is_absolute()
            assert (destination / value["path"]).exists()
    assert fingerprint_files(list(source_project.rglob("*.json")), source_project) == before
    assert not any(
        name.startswith("models/") or name.startswith("results/") for name in manifest["files"]
    )
    (destination / "resources/embeddings/glove_en_300.vec").write_text("changed")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_input(destination)


def test_pilot_diagnostic_is_not_cuda_and_does_not_open_test(source_project, tmp_path):
    output = tmp_path / "input.zip"
    build_input(source_project, output, ["sst2"])
    destination = tmp_path / "extracted"
    extract_verified(output, MANIFEST, destination)
    # Worker reads train only even when the bundled test/val are unavailable.
    (destination / "data/processed/sst2/test.parquet").unlink()
    (destination / "data/processed/sst2/val.parquet").unlink()
    result = pilot_one(destination, "sst2", "fasttext", "text", device="cpu", steps=1)
    assert result["cuda_validated"] is False
    assert result["training_peaks"] is None and result["xai_peaks"] is None
    assert result["prediction_parity_max_abs"] < 1e-5
    assert len(result["training_step_seconds"]) == 1
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="unavailable"):
            pilot_one(destination, "sst2", "scratch", "text")


def test_invalid_matrix_or_stale_source_proof_rejected(source_project, tmp_path):
    assert len(pilot_jobs(["sst2", "snli", "polemo2", "cdsc_e"])) == 15
    with pytest.raises(ValueError):
        pilot_jobs(["sst2", "sst2"])
    path = source_project / "results/glove_en_300_preparation.json"
    report = json.loads(path.read_text())
    report["data_fingerprints"].pop("data/processed/sst2/train.parquet")
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="preparation data"):
        build_input(source_project, tmp_path / "invalid.zip", ["sst2"])
    assert not (tmp_path / "invalid.zip").exists()


def test_cpu_export_stays_partial_and_rejects_cuda_label(source_project, tmp_path):
    from neural.bilstm_bundle import export_pilot

    output = tmp_path / "input.zip"
    build_input(source_project, output, ["sst2"])
    root = tmp_path / "portable"
    extract_verified(output, MANIFEST, root)
    manifest = verify_input(root)
    result = pilot_one(root, "sst2", "scratch", "text", device="cpu", steps=1)
    result["bundle_id"] = manifest["bundle_id"]
    path = (
        root / "results/bilstm_gpu_pilot" / manifest["bundle_id"] / "sst2--text--scratch--cpu.json"
    )
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(result))
    exported = export_pilot(root, tmp_path / "partial.zip", "cpu")
    assert exported["complete"] is False and exported["cuda_validated"] is False
    result["cuda_validated"] = True
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="mislabeled"):
        export_pilot(root, tmp_path / "invalid.zip", "cpu")


def test_notebook_bootstrap_checks_hashes_before_execution(tmp_path):
    import hashlib
    import zipfile

    notebook = json.loads((PROJECT_ROOT / "notebooks/07_colab_bilstm_cuda_pilot.ipynb").read_text())
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for cell in cells:
        compile(cell, "notebook", "exec")
    bootstrap = cells[1]
    raw = b"not executed by bootstrap"
    manifest = {
        "kind": "bilstm_training_input",
        "schema_version": 1,
        "bundle_id": "fixture",
        "files": {"example.py": {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}},
    }
    archive = tmp_path / "valid.zip"
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr(MANIFEST, json.dumps(manifest))
        target.writestr("example.py", raw)
    namespace = {"input_zip": archive, "CONTENT": tmp_path}
    exec(bootstrap, namespace)
    assert (namespace["ROOT"] / "example.py").read_bytes() == raw
    with zipfile.ZipFile(tmp_path / "tampered.zip", "w") as target:
        target.writestr(MANIFEST, json.dumps(manifest))
        target.writestr("example.py", b"altered")
    with pytest.raises(AssertionError):
        exec(bootstrap, {"input_zip": tmp_path / "tampered.zip", "CONTENT": tmp_path})
