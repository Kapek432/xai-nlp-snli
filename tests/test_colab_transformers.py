"""Training bundles carry primary data and export only integrity-checked progress."""

import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml

from common.config import load_config
from common.runs import fingerprint_files
from common.tasks import DATASETS
from neural.transformer_experiments import tuning_grid
from scripts.package_colab_transformers import build_bundle, export_results
from tests.test_transformer_training import frames


def make_project(root):
    for name in [
        "neural/transformer_training.py",
        "explain/ig.py",
        "scripts/train_transformers.py",
    ]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# source")
    for name, content in [
        ("pyproject.toml", "[project]"),
        ("uv.lock", "# lock"),
        ("README.md", "# project"),
        (".env", "secret"),
    ]:
        (root / name).write_text(content)
    config = load_config()
    (root / "configs").mkdir()
    (root / "configs/config.yaml").write_text(yaml.safe_dump(config))
    for dataset, spec in DATASETS.items():
        directory = root / "data/processed" / dataset
        directory.mkdir(parents=True)
        summary = {
            "task": dataset,
            "dataset_id": dataset,
            "language": spec.language,
            "label_names": spec.label_names,
            "splits": {},
        }
        for split, frame in frames(dataset).items():
            path = directory / f"{split}.parquet"
            frame.to_parquet(path, index=False)
            summary["splits"][split] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        (directory / "summary.json").write_text(json.dumps(summary))
    return config


def history(root, name, kind, result, *, checkpoint=False):
    directory = root / "results/experiments" / name / "runs" / f"run-{name}"
    directory.mkdir(parents=True)
    source = directory / "source/neural/transformer_training.py"
    source.parent.mkdir(parents=True)
    source.write_bytes((root / "neural/transformer_training.py").read_bytes())
    result.update(run_id=f"run-{name}", history_directory=str(directory.relative_to(root)))
    output = directory / ("selection.json" if kind == "transformer_selection" else "result.json")
    outputs = [output]
    if checkpoint:
        folder = directory / "checkpoint"
        folder.mkdir()
        result["checkpoint_path"] = str(folder.relative_to(root))
        (folder / "model.safetensors").write_bytes(b"unit-test-weight-bytes")
        spec = DATASETS["sst2"]
        src = load_config()["transformer"]["sources"]["en"]
        (folder / "xai_wrapper.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "dataset_id": "sst2",
                    "label_names": spec.label_names,
                    "run_id": f"run-{name}",
                    "checkpoint_role": "fine_tuned",
                    "model_source": src["repo_id"],
                    "source_revision": src["revision"],
                }
            )
        )
        outputs += list(folder.iterdir())
    output.write_text(json.dumps(result))
    manifest = {
        "run_id": f"run-{name}",
        "kind": kind,
        "status": "completed",
        "source_fingerprints": fingerprint_files([root / "neural/transformer_training.py"], root),
        "outputs": fingerprint_files(outputs, directory),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    if kind != "transformer_selection":
        (directory.parent.parent / f"{kind}_run.json").write_text(json.dumps(manifest))
    return result, directory


def make_results(root, *, finals=True):
    config = make_project(root)
    build_bundle(root, root / "input.zip")
    with ZipFile(root / "input.zip") as archive:
        (root / "transformer_training_bundle_manifest.json").write_bytes(
            archive.read("transformer_training_bundle_manifest.json")
        )
    directory = root / "results/transformer_training/sst2"
    directory.mkdir(parents=True)
    context = {
        "factory": "pretrained",
        "requested_device": "cuda",
        "source": config["transformer"]["sources"]["en"],
    }
    trials = []
    for i, params in enumerate(tuning_grid(config, "sst2")):
        trial, _ = history(
            root,
            f"trial-{i}",
            "transformer_tuning_trial",
            {
                "dataset_id": "sst2",
                "seed": 42,
                "device": "cuda",
                "context": context,
                "hyperparameters": params,
                "fit": {"best_validation": {"accuracy": 0.5}, "selection_split": "val"},
            },
        )
        trials.append(trial)
    selection, _ = history(
        root,
        "selection",
        "transformer_selection",
        {
            "dataset_id": "sst2",
            "selection_split": "val",
            "context": context,
            "trials": trials,
            "best_trial": 0,
            "selected_hyperparameters": trials[0]["hyperparameters"],
        },
    )
    (directory / "selection.json").write_text(json.dumps(selection))
    session = {
        "schema_version": 1,
        "dataset_id": "sst2",
        "selection_run_id": selection["run_id"],
        "selection_path": "results/transformer_training/sst2/selection.json",
        "expected_seeds": [42, 43, 44],
        "finals": {},
    }
    if finals:
        parameters = {
            **selection["selected_hyperparameters"],
            "epochs": config["transformer"]["defaults"]["epochs"],
            "patience": config["transformer"]["defaults"]["patience"],
        }
        for seed in [42, 43, 44]:
            result, _ = history(
                root,
                f"final-{seed}",
                "transformer_train",
                {
                    "dataset_id": "sst2",
                    "seed": seed,
                    "experiment_id": f"final-{seed}",
                    "selection_run_id": selection["run_id"],
                    "device": "cuda",
                    "context": context,
                    "hyperparameters": parameters,
                    "fit": {"selection_split": "val"},
                    "metrics": {s: {"n": len(f)} for s, f in frames().items()},
                },
                checkpoint=True,
            )
            session["finals"][str(seed)] = {
                k: result[k]
                for k in [
                    "run_id",
                    "experiment_id",
                    "history_directory",
                    "checkpoint_path",
                    "seed",
                    "device",
                ]
            }
    session["complete"] = finals
    (directory / "session.json").write_text(json.dumps(session))
    validation = root / "results/transformer_training/validation"
    validation.mkdir()
    (validation / "cuda_tests.xml").write_text(
        "<testsuites><testsuite>"
        + "".join(f'<testcase name="test_cuda_training_smoke[{d}]"/>' for d in ["sst2", "polemo2"])
        + "</testsuite></testsuites>"
    )
    return config


def test_training_bundle_contains_all_primary_splits_and_no_checkpoint_or_env(tmp_path):
    make_project(tmp_path)
    output = tmp_path / "bundle.zip"
    build_bundle(tmp_path, output)
    with ZipFile(output) as archive:
        names = archive.namelist()
        assert "neural/transformer_training.py" in names and "explain/ig.py" in names
        assert all(
            f"data/processed/{d}/{s}.parquet" in names
            for d in DATASETS
            for s in ["train", "val", "test"]
        )
        assert ".env" not in names and not any(n.startswith("models/") for n in names)


def test_full_export_has_three_real_checkpoint_namespaces(tmp_path):
    make_results(tmp_path)
    export_results(tmp_path, tmp_path / "outputs.zip", "sst2")
    with ZipFile(tmp_path / "outputs.zip") as archive:
        manifest = json.loads(archive.read("transformer_training_output_manifest.json"))
        assert manifest["complete"] is True and manifest["completed_seeds"] == [42, 43, 44]
        assert sum(n.endswith("model.safetensors") for n in archive.namelist()) == 3
        assert sum(n.endswith("transformer_tuning_trial_run.json") for n in archive.namelist()) == 8
        assert sum(n.endswith("transformer_train_run.json") for n in archive.namelist()) == 3


def test_skipped_cuda_training_cannot_be_exported(tmp_path):
    make_results(tmp_path)
    path = tmp_path / "results/transformer_training/validation/cuda_tests.xml"
    path.write_text(path.read_text().replace("/>", "><skipped/></testcase>", 1))
    with pytest.raises(ValueError, match="CUDA"):
        export_results(tmp_path, tmp_path / "out.zip", "sst2")


def test_partial_export_is_explicit_and_does_not_claim_training_completed(tmp_path):
    make_results(tmp_path, finals=False)
    with pytest.raises(ValueError):
        export_results(tmp_path, tmp_path / "bad.zip", "sst2")
    export_results(tmp_path, tmp_path / "partial.zip", "sst2", allow_partial=True)
    with ZipFile(tmp_path / "partial.zip") as archive:
        manifest = json.loads(archive.read("transformer_training_output_manifest.json"))
        assert manifest["complete"] is False and manifest["completed_seeds"] == []


@pytest.mark.parametrize("stale_selection", [False, True])
def test_interrupted_tuning_can_export_completed_trials_before_selection(tmp_path, stale_selection):
    config = make_results(tmp_path, finals=False)
    directory = tmp_path / "results/transformer_training/sst2"
    selection = json.loads((directory / "selection.json").read_text())
    trials = selection["trials"][:2]
    if stale_selection:
        new_trial, _ = history(
            tmp_path, "new-trial", "transformer_tuning_trial", dict(trials[0])
        )
        trials[0] = new_trial
    else:
        (directory / "selection.json").unlink()
    (directory / "session.json").unlink()
    (directory / "tuning_progress.json").write_text(
        json.dumps(
            {
                "dataset_id": "sst2",
                "selection_split": "val",
                "grid": tuning_grid(config, "sst2"),
                "trials": trials,
            }
        )
    )
    with pytest.raises(ValueError, match="unfinished"):
        export_results(tmp_path, tmp_path / "full.zip", "sst2")
    export_results(tmp_path, tmp_path / "partial.zip", "sst2", allow_partial=True)
    with ZipFile(tmp_path / "partial.zip") as archive:
        manifest = json.loads(archive.read("transformer_training_output_manifest.json"))
        assert manifest["completed_tuning_trials"] == 2 and manifest["complete"] is False
        assert sum(n.endswith("transformer_tuning_trial_run.json") for n in archive.namelist()) == 2


def test_corrupted_checkpoint_or_skipped_cuda_cannot_be_exported(tmp_path):
    make_results(tmp_path)
    path = next((tmp_path / "results").rglob("model.safetensors"))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA|hash"):
        export_results(tmp_path, tmp_path / "out.zip", "sst2")


def test_training_notebook_is_valid_python_and_preserves_resume_and_seed_protocol():
    notebook = json.loads(Path("notebooks/05_colab_train_transformers.ipynb").read_text())
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    for cell in cells:
        ast.parse(cell)
    joined = "\n".join(cells)
    assert "torch.cuda.is_available()" in joined and "--allow-partial" in joined
    assert "--mode" in joined and "tune" in joined and "train" in joined
    assert 'Path(f"/content/{DATASET}_training_outputs.zip")' in joined
