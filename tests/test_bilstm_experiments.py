"""Real small CPU trials verify selection, resume and artifact isolation."""

import copy
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

import neural.bilstm_experiments as experiments
from common.config import PROJECT_ROOT, load_config
from common.tasks import get_dataset


@pytest.fixture
def setup_run(tmp_path, monkeypatch):
    for name in experiments.SOURCES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / name, path)
    monkeypatch.setattr(experiments, "PROJECT_ROOT", tmp_path)
    config = load_config(PROJECT_ROOT / "configs/bilstm_variants.yaml")
    config["paths"] = {
        "results": str(tmp_path / "results"),
        "data_processed": str(tmp_path / "data"),
    }
    config["experiment_protocol"]["training_seeds"] = [42, 43]
    settings = config["bilstm_variants"]
    settings.update(tuning_epochs=1, tuning_patience=1, final_epochs=1, final_patience=1)
    settings["defaults"].update(embed_dim=2, hidden_size=2, dropout=0, min_freq=1, batch_size=4)
    settings["grid"] = {"lr": [0.01, 0.02]}
    return config, tmp_path


def prepare(config, dataset_id, include_test=False):
    spec = get_dataset(dataset_id)
    directory = Path(config["paths"]["data_processed"]) / dataset_id
    directory.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset_id": dataset_id,
        "language": spec.language,
        "label_names": {str(k): v for k, v in spec.label_names.items()},
        "splits": {},
    }
    for split in ["train", "val", "test"]:
        labels = list(spec.label_names)
        frame = pd.DataFrame({"label": labels})
        if spec.task_type == "sentiment":
            frame["text"] = [f"{split} good {label}" for label in labels]
        else:
            frame["premise"] = [f"{split} good {label}" for label in labels]
            frame["hypothesis"] = [f"hypothesis {label}" for label in labels]
        path = directory / f"{split}.parquet"
        frame.to_parquet(path)
        summary["splits"][split] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if split == "test" and not include_test:
            path.rename(directory / "test.heldout")
    (directory / "summary.json").write_text(json.dumps(summary))


def source_for(root, language):
    path = root / "vectors.vec"
    path.write_text("1 2\ngood 1 2\n")
    return dict(
        kind="fasttext",
        path=str(path),
        language=language,
        version="fixture-v1",
        source="synthetic fixture",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def test_equal_grid_and_no_implicit_training():
    config = load_config(PROJECT_ROOT / "configs/bilstm_variants.yaml")
    original = copy.deepcopy(config)
    for dataset in ("sst2", "snli", "polemo2", "cdsc_e"):
        language = get_dataset(dataset).language
        for embedding in (
            ["scratch", "fasttext", "glove"] if language == "en" else ["scratch", "fasttext"]
        ):
            source = None if embedding == "scratch" else {"kind": embedding, "language": language}
            result = experiments.run_variants(
                config, dataset, embedding, phase="plan", source=source
            )
            assert result["trial_count"] == 16
            assert {entry["embed_dim"] for entry in result["grid"]} == {300}
    assert config == original


@pytest.mark.parametrize(
    "dataset,architecture",
    [
        ("sst2", None),
        ("snli", "a"),
        ("polemo2", None),
        ("cdsc_e", "a"),
        ("snli", "b"),
        ("cdsc_e", "b"),
    ],
)
def test_resume_selection_then_replicas(setup_run, dataset, architecture):
    config, root = setup_run
    prepare(config, dataset)
    source = source_for(root, get_dataset(dataset).language)
    args = dict(
        config=config,
        dataset_id=dataset,
        embedding="fasttext",
        source=source,
        architecture=architecture,
    )
    first = experiments.run_variants(**args, phase="tune", max_new_trials=1)
    assert not first["complete"]
    completed = experiments.run_variants(**args, phase="tune", max_new_trials=1)
    assert completed["complete"]  # Cached first trial does not consume the new-job cap.
    repeated = experiments.run_variants(**args, phase="tune")
    assert completed == repeated
    selection_path = Path(completed["selection"])
    selection = json.loads(selection_path.read_text())
    assert len({trial["run_id"] for trial in selection["trials"]}) == 2
    for trial in selection["trials"]:
        manifest = json.loads(((root / trial["history_directory"]) / "manifest.json").read_text())
        assert not any(name.endswith("test.parquet") for name in manifest["inputs"])
        assert str(root / "vectors.vec") not in manifest["inputs"]  # project-relative key
        assert "vectors.vec" in manifest["inputs"]
        assert set(trial["metrics"]) == {"val"}
    # Adding held-out test bytes must not alter the already frozen train/val summary.
    directory = Path(config["paths"]["data_processed"]) / dataset
    shutil.copy2(directory / "test.heldout", directory / "test.parquet")
    final = experiments.run_variants(**args, phase="train")
    assert len(final["replicas"]) == 2
    assert len({replica["checkpoint"] for replica in final["replicas"]}) == 2
    assert {replica["experiment"]["training_seed"] for replica in final["replicas"]} == {42, 43}
    for replica in final["replicas"]:
        assert set(replica["metrics"]) == {"val", "test"}
        assert replica["selection_run_id"] == selection["run_id"]
        assert (root / replica["checkpoint"]).is_file()
    assert experiments.run_variants(**args, phase="train") == final


def test_tampered_selection_is_rejected_before_training(setup_run, monkeypatch):
    config, root = setup_run
    prepare(config, "sst2")
    done = experiments.run_variants(config, "sst2", "scratch", phase="tune")
    path = Path(done["selection"])
    selection = json.loads(path.read_text())
    selection["best"]["hparams"]["lr"] = 999
    path.write_text(json.dumps(selection))
    monkeypatch.setattr(experiments, "train_bilstm", lambda *a, **kw: pytest.fail("trained"))
    with pytest.raises(ValueError, match="verified validation history"):
        experiments.run_variants(config, "sst2", "scratch", phase="train")


def test_tampered_checkpoint_not_resumed(setup_run):
    config, root = setup_run
    prepare(config, "sst2")
    done = experiments.run_variants(config, "sst2", "scratch", phase="tune")
    (root / done["best"]["checkpoint"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checkpoint hash"):
        experiments.run_variants(config, "sst2", "scratch", phase="tune")


def test_registration_cli_validates_source_and_preserves_existing_manifest(tmp_path):
    import subprocess
    import sys

    vectors = tmp_path / "vectors.vec"
    vectors.write_text("1 2\ngood 1 2\n")
    output = tmp_path / "source.json"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/register_embedding_source.py"),
        "--vectors",
        str(vectors),
        "--kind",
        "fasttext",
        "--language",
        "en",
        "--version",
        "fixture-v1",
        "--source",
        "synthetic",
        "--dimension",
        "2",
        "--output",
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    metadata = json.loads(output.read_text())
    assert metadata["sha256"] == hashlib.sha256(vectors.read_bytes()).hexdigest()
    vectors.write_text("1 2\ngood nan 2\n")
    original = output.read_bytes()
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert output.read_bytes() == original
    command[-1] = str(tmp_path / "invalid.json")
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert not (tmp_path / "invalid.json").exists()
