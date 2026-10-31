"""Exercise backup/resume through three fresh interpreters on synthetic CPU data."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml

from common.archives import extract_verified, verified_archive
from common.runs import _write_json, fingerprint_files
from neural.bilstm_backups import ARCHIVE_MANIFEST
from neural.bilstm_bundle import MANIFEST, build_input


def main():
    """Keep reviewable artifacts; diagnostics never become scientific training results."""
    artifacts = ROOT / "results/large/bilstm_resume_selftest" / uuid4().hex[:12]
    source = artifacts / "input-source"
    for folder in ("common", "data_io", "neural", "baselines", "explain", "eval", "api", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            target = source / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in ("pyproject.toml", "uv.lock", "README.md", "configs/bilstm_variants.yaml"):
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    config_path = source / "configs/bilstm_variants.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["experiment_protocol"]["training_seeds"] = [42]
    settings = config["bilstm_variants"]
    settings.update(tuning_epochs=1, tuning_patience=1, final_epochs=1, final_patience=1)
    settings["defaults"].update(hidden_size=2, min_freq=1, dropout=0, batch_size=2)
    settings["grid"] = {"hidden_size": [2], "lr": [0.01, 0.02], "dropout": [0], "batch_size": [2]}
    config_path.write_text(yaml.safe_dump(config))
    data = source / "data/processed/sst2"
    data.mkdir(parents=True)
    for split in ("train", "val", "test"):
        pd.DataFrame({"text": [f"good {split}", f"bad {split}"], "label": [1, 0]}).to_parquet(
            data / f"{split}.parquet"
        )
    (data / "summary.json").write_text(json.dumps({"task": "sst2"}))
    for kind in ("glove", "fasttext"):
        name = f"{kind}_en_300"
        compact = source / "data/large/embeddings/compact" / f"{name}.vec"
        compact.parent.mkdir(parents=True, exist_ok=True)
        vector = " ".join(["0.1"] * 300)
        compact.write_text(
            ("2 300\n" if kind == "fasttext" else "") + f"good {vector}\nbad {vector}\n"
        )
        metadata = source / "results/large/embedding_sources" / f"{name}.json"
        metadata.parent.mkdir(parents=True, exist_ok=True)
        info = fingerprint_files([compact], compact.parent)[compact.name]
        _write_json(
            metadata,
            dict(
                kind=kind,
                path=str(compact),
                source="synthetic CPU fixture",
                version="fixture-v1",
                language="en",
                sha256=info["sha256"],
            ),
        )
        _write_json(
            source / "results" / f"{name}_preparation.json",
            {
                "source_manifest": str(metadata),
                "min_freq": 1,
                "upstream": {"source": "synthetic"},
                "data_fingerprints": fingerprint_files(list(data.glob("*")), source),
                "source_fingerprints": fingerprint_files([source / "neural/vocab.py"], source),
                "extraction": {
                    "derived_fingerprint": info,
                    "archive_fingerprint": {"sha256": "a" * 64},
                    "uncompressed_sha256": "b" * 64,
                    "filter": "synthetic train only",
                },
            },
        )
    archive = artifacts / "input.zip"
    bundle = build_input(source, archive, ["sst2"])
    backup = artifacts / "persistent-backup"
    counts, first_objects = [], None
    for number, cap in ((1, 1), (2, 1), (3, None)):
        vm = artifacts / f"vm-{number}"
        extract_verified(archive, MANIFEST, vm)
        command = [
            sys.executable,
            "scripts/run_colab_bilstm_training.py",
            "--device",
            "cpu",
            "--backup-dir",
            str(backup.resolve()),
        ]
        if cap:
            command += ["--max-new-jobs", str(cap)]
        with (artifacts / f"phase-{number}.log").open("w") as log:
            subprocess.run(command, cwd=vm, stdout=log, stderr=subprocess.STDOUT, check=True)
        head_path = backup / bundle["bundle_id"] / "latest.json"
        head = json.loads(head_path.read_text())
        _write_json(artifacts / f"phase-{number}-head.json", head)
        histories = {
            key: entry
            for key, entry in head["objects"].items()
            if entry["kind"] == "bilstm_completed_history"
        }
        if first_objects is None:
            first_objects = histories
        assert all(histories[key] == entry for key, entry in first_objects.items())
        counts.append(len(histories))
    assert counts == [1, 2, 9]
    for entry in head["objects"].values():
        path = backup / bundle["bundle_id"] / "objects" / entry["name"]
        with verified_archive(path, ARCHIVE_MANIFEST) as (_, manifest):
            assert sum(name.endswith(".pt") for name in manifest["files"]) <= 1
    proof = {
        "complete": True,
        "device": "cpu",
        "cuda_training_validated": False,
        "scope": "synthetic data, three separate VM roots/interpreters, no repeated completed jobs",
        "completed_jobs_per_phase": counts,
        "original_completed_object_preserved": True,
        "single_checkpoint_copy_per_object": True,
        "bundle_id": bundle["bundle_id"],
        "artifacts": str(artifacts),
        "input_archive_fingerprint": fingerprint_files([archive], ROOT),
        "source_fingerprints": fingerprint_files(
            [
                ROOT / name
                for name in (
                    "neural/bilstm_experiments.py",
                    "neural/bilstm_backups.py",
                    "neural/bilstm_bundle.py",
                    "scripts/run_colab_bilstm_training.py",
                    "scripts/verify_bilstm_resume.py",
                )
            ],
            ROOT,
        ),
    }
    _write_json(ROOT / "results/bilstm_training_resume_verification.json", proof)
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
