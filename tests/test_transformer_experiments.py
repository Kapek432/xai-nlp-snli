"""Tuning isolation, final checkpoint provenance and resumable completed jobs."""

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from common.config import load_config
from data_io.transformer_splits import load_transformer_splits
from neural.transformer_experiments import train_selected_transformer, tune_transformer, tuning_grid
from tests.test_transformer import tiny_wrapper
from tests.test_transformer_training import frames


def project(tmp_path, dataset="sst2"):
    config = copy.deepcopy(load_config())
    config["paths"] = {k: str(tmp_path / k) for k in config["paths"]}
    config["transformer"]["defaults"].update(
        epochs=1,
        patience=1,
        batch_size=2,
        gradient_accumulation=1,
        learning_rate=0.001,
        warmup_ratio=0.0,
    )
    config["transformer"]["datasets"][dataset]["max_lengths"] = [12]
    config["transformer"]["tuning"].update(
        epochs=1, patience=1, learning_rate=[0.001], weight_decay=[0.0]
    )
    directory = Path(config["paths"]["data_processed"]) / dataset
    directory.mkdir(parents=True)
    summary = {"task": dataset, "splits": {}}
    for name, frame in frames(dataset).items():
        path = directory / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        summary["splits"][name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (directory / "summary.json").write_text(json.dumps(summary))
    return config, directory


def factory(dataset, source, seed):
    wrapper = tiny_wrapper(dataset)
    torch.manual_seed(seed)
    wrapper.model.classifier.reset_parameters()
    return wrapper.model, wrapper.tokenizer


def test_tuning_loader_never_opens_test_parquet(tmp_path):
    _, directory = project(tmp_path)
    (directory / "test.parquet").write_bytes(b"do not read test")
    splits, inputs = load_transformer_splits(directory, "sst2", ("train", "val"))
    assert set(splits) == {"train", "val"}
    assert directory / "test.parquet" not in inputs


def test_equal_tuning_budget_is_eight_candidates_per_dataset():
    config = load_config()
    for dataset in ["sst2", "snli", "polemo2", "cdsc_e"]:
        assert len(tuning_grid(config, dataset)) == 8


def test_interrupted_tuning_records_and_reuses_completed_trial(tmp_path):
    config, _ = project(tmp_path)
    config["transformer"]["tuning"]["learning_rate"] = [0.001, 0.002]
    calls = 0

    def interrupted(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("session interrupted")
        return factory(*args)

    with pytest.raises(RuntimeError, match="interrupted"):
        tune_transformer(config, "sst2", torch.device("cpu"), model_factory=interrupted)
    path = Path(config["paths"]["results"]) / "transformer_training/sst2/tuning_progress.json"
    progress = json.loads(path.read_text())
    assert len(progress["trials"]) == 1 and progress["complete"] is False
    completed = progress["trials"][0]["run_id"]
    selection = tune_transformer(config, "sst2", torch.device("cpu"), model_factory=factory)
    assert selection["trials"][0]["run_id"] == completed
    assert json.loads(path.read_text())["complete"] is True


def test_completed_training_resumes_after_project_directory_changes(tmp_path, monkeypatch):
    import neural.transformer_experiments as module

    original = tmp_path / "original"
    original.mkdir()
    config, _ = project(original)
    for name in module.SOURCES:
        source = module.PROJECT_ROOT / name
        destination = original / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    monkeypatch.setattr(module, "PROJECT_ROOT", original)
    selection = tune_transformer(config, "sst2", torch.device("cpu"), model_factory=factory)
    result = train_selected_transformer(
        config, "sst2", 42, torch.device("cpu"), model_factory=factory
    )
    moved = tmp_path / "moved"
    shutil.copytree(original, moved)
    config["paths"] = {
        key: str(moved / Path(value).relative_to(original))
        for key, value in config["paths"].items()
    }
    monkeypatch.setattr(module, "PROJECT_ROOT", moved)

    def forbidden(*args):
        pytest.fail("Moved completed run should resume without model initialization")

    resumed_selection = tune_transformer(
        config, "sst2", torch.device("cpu"), model_factory=forbidden
    )
    resumed = train_selected_transformer(
        config, "sst2", 42, torch.device("cpu"), model_factory=forbidden
    )
    assert resumed_selection["run_id"] == selection["run_id"]
    assert resumed["run_id"] == result["run_id"]
    assert Path(resumed["checkpoint_path"]).is_relative_to(moved)


def test_interrupted_cache_recovery_does_not_shrink_saved_tuning_progress(tmp_path, monkeypatch):
    import neural.transformer_experiments as module

    config, _ = project(tmp_path)
    config["transformer"]["tuning"]["learning_rate"] = [0.001, 0.002, 0.003]
    calls = 0

    def interrupted(*args):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("initial interruption")
        return factory(*args)

    with pytest.raises(RuntimeError, match="initial"):
        tune_transformer(config, "sst2", torch.device("cpu"), model_factory=interrupted)
    path = Path(config["paths"]["results"]) / "transformer_training/sst2/tuning_progress.json"
    original = json.loads(path.read_text())
    assert len(original["trials"]) == 2
    real_job, recovered = module._run_job, 0

    def interrupted_recovery(*args, **kwargs):
        nonlocal recovered
        recovered += 1
        if recovered == 2:
            raise RuntimeError("cache interruption")
        return real_job(*args, **kwargs)

    monkeypatch.setattr(module, "_run_job", interrupted_recovery)
    with pytest.raises(RuntimeError, match="cache"):
        tune_transformer(config, "sst2", torch.device("cpu"), model_factory=factory)
    assert json.loads(path.read_text()) == original


def test_end_to_end_tune_train_resume_and_tamper_rejection(tmp_path):
    config, _ = project(tmp_path)
    selection = tune_transformer(config, "sst2", torch.device("cpu"), model_factory=factory)
    assert selection["selection_split"] == "val" and len(selection["trials"]) == 1
    result = train_selected_transformer(
        config, "sst2", 42, torch.device("cpu"), model_factory=factory
    )
    assert result["metrics"]["test"]["n"] == len(frames()["test"])
    checkpoint = Path(result["checkpoint_path"]) / "model.safetensors"
    assert checkpoint.is_file()

    def forbidden(*args):
        raise AssertionError("Completed training must be reused")

    resumed = train_selected_transformer(
        config, "sst2", 42, torch.device("cpu"), model_factory=forbidden
    )
    assert resumed["run_id"] == result["run_id"]
    others = [
        train_selected_transformer(config, "sst2", seed, torch.device("cpu"), model_factory=factory)
        for seed in (43, 44)
    ]
    assert len({result["run_id"], *(item["run_id"] for item in others)}) == 3
    assert len({result["experiment_id"], *(item["experiment_id"] for item in others)}) == 3
    checkpoint.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA|hash"):
        train_selected_transformer(config, "sst2", 42, torch.device("cpu"), model_factory=forbidden)


def test_changed_train_data_rejects_old_validation_selection(tmp_path):
    config, directory = project(tmp_path)
    tune_transformer(config, "sst2", torch.device("cpu"), model_factory=factory)
    frame = pd.read_parquet(directory / "train.parquet")
    frame.loc[0, "text"] = "changed training source"
    frame.to_parquet(directory / "train.parquet", index=False)
    summary = json.loads((directory / "summary.json").read_text())
    summary["splits"]["train"]["sha256"] = hashlib.sha256(
        (directory / "train.parquet").read_bytes()
    ).hexdigest()
    (directory / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="selection|fingerprint"):
        train_selected_transformer(config, "sst2", 42, torch.device("cpu"), model_factory=factory)


def test_unpinned_model_revision_fails_before_factory(tmp_path):
    config, _ = project(tmp_path)
    config["transformer"]["sources"]["en"]["revision"] = "main"
    with pytest.raises(ValueError, match="revision"):
        tune_transformer(
            config,
            "sst2",
            torch.device("cpu"),
            model_factory=lambda *a: pytest.fail("factory called"),
        )


def test_training_import_is_not_shadowed_by_installed_scripts_package(tmp_path):
    foreign = tmp_path / "foreign/scripts"
    foreign.mkdir(parents=True)
    (foreign / "__init__.py").write_text("# unrelated installed scripts")
    completed = subprocess.run(
        [sys.executable, "-c", "import neural.transformer_experiments"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYTHONPATH": str(foreign.parent)},
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_cli_records_partial_then_complete_seed_session(tmp_path, monkeypatch):
    import scripts.train_transformers as cli

    config, _ = project(tmp_path)
    monkeypatch.setattr(cli, "load_config", lambda: config)
    cli.main(
        ["--dataset", "sst2", "--mode", "tune-and-train", "--seeds", "42", "--device", "cpu"],
        model_factory=factory,
    )
    path = Path(config["paths"]["results"]) / "transformer_training/sst2/session.json"
    first = json.loads(path.read_text())
    assert first["complete"] is False and set(first["finals"]) == {"42"}
    cli.main(
        ["--dataset", "sst2", "--mode", "train", "--seeds", "43", "44", "--device", "cpu"],
        model_factory=factory,
    )
    final = json.loads(path.read_text())
    assert final["complete"] is True and set(final["finals"]) == {"42", "43", "44"}
