"""Run history must remain reproducible and failed runs must not publish."""

import json

import pytest

from common.runs import ExperimentRun, config_for_manifest, fingerprint_files, tuning_matches_data


def test_completed_runs_preserve_artifacts_and_link_inputs(tmp_path):
    (tmp_path / "pipeline.py").write_text("seed = 7\n")
    data = tmp_path / "data.parquet"
    data.write_bytes(b"dataset-v1")
    results = tmp_path / "results"
    for value in ("first", "second"):
        with ExperimentRun(tmp_path, results, "baseline_train", {"seed": 7}, [data]) as run:
            artifact = run.directory / "results" / "metrics.csv"
            artifact.parent.mkdir()
            artifact.write_text(value)
            run.publish({artifact: results / "metrics.csv"})
    manifests = list((results / "runs").glob("*/manifest.json"))
    assert len(manifests) == 2
    assert (results / "metrics.csv").read_text() == "second"
    assert {p.parent.joinpath("results/metrics.csv").read_text() for p in manifests} == {
        "first",
        "second",
    }
    manifest = json.loads((results / "baseline_train_run.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["seed"] == 7
    assert manifest["inputs"]["data.parquet"]["sha256"]
    assert manifest["outputs"]["results/metrics.csv"]["sha256"]
    assert manifest["source_fingerprints"]
    assert manifest["versions"]["python"]
    assert (results / "runs" / manifest["run_id"] / "source/pipeline.py").read_text() == (
        "seed = 7\n"
    )


def test_failed_run_does_not_replace_previous_results(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "metrics.csv").write_text("previous")
    with pytest.raises(RuntimeError, match="training failed"):
        with ExperimentRun(tmp_path, results, "train", {"seed": 7}, []):
            raise RuntimeError("training failed")
    assert (results / "metrics.csv").read_text() == "previous"
    manifest = json.loads(next((results / "runs").glob("*/manifest.json")).read_text())
    assert manifest["status"] == "failed"
    assert not (results / "train_run.json").exists()


def test_changed_data_rejects_tuning_results(tmp_path):
    data = tmp_path / "train.parquet"
    data.write_bytes(b"v1")
    payload = {"data_fingerprints": fingerprint_files([data], tmp_path)}
    assert tuning_matches_data(payload, [data], tmp_path)
    data.write_bytes(b"v2")
    assert not tuning_matches_data(payload, [data], tmp_path)
    assert not tuning_matches_data({}, [data], tmp_path)  # Legacy tuning has no provenance.


def test_input_changes_during_training_prevent_publication(tmp_path):
    data = tmp_path / "train.parquet"
    data.write_bytes(b"v1")
    results = tmp_path / "results"
    with pytest.raises(ValueError, match="changed"):
        with ExperimentRun(tmp_path, results, "train", {"seed": 7}, [data]) as run:
            artifact = run.directory / "metrics.csv"
            artifact.write_text("new")
            data.write_bytes(b"v2")
            run.publish({artifact: results / "metrics.csv"})
    assert not (results / "metrics.csv").exists()


def test_publication_failure_rolls_back_models_and_metrics(tmp_path, monkeypatch):
    import os

    results = tmp_path / "results"
    results.mkdir()
    model = tmp_path / "model.pt"
    model.write_bytes(b"previous-model")
    metrics = results / "metrics.csv"
    metrics.write_text("previous-metrics")
    replace = os.replace

    def fail_manifest(source, target):
        if str(target).endswith("train_run.json"):
            raise OSError("cannot publish manifest")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail_manifest)
    with pytest.raises(OSError, match="cannot publish"):
        with ExperimentRun(tmp_path, results, "train", {"seed": 7}, []) as run:
            new_model = run.directory / "model.pt"
            new_model.write_bytes(b"new-model")
            new_metrics = run.directory / "metrics.csv"
            new_metrics.write_text("new-metrics")
            run.publish({new_model: model, new_metrics: metrics})
    assert model.read_bytes() == b"previous-model"
    assert metrics.read_text() == "previous-metrics"
    assert not (results / "train_run.json").exists()


def test_manifest_stores_paths_relative_to_project_root(tmp_path):
    data = tmp_path / "data.parquet"
    data.write_bytes(b"v1")
    results = tmp_path / "results"
    absolute_config = {
        "seed": 7,
        "paths": {
            "data_raw": str(tmp_path / "data" / "raw"),
            "data_processed": str(tmp_path / "data" / "processed"),
            "models": str(tmp_path / "models"),
            "results": str(results),
        },
    }
    with ExperimentRun(tmp_path, results, "train", absolute_config, [data]) as run:
        artifact = run.directory / "metrics.csv"
        artifact.write_text("ok")
        run.publish({artifact: results / "metrics.csv"})
    manifest = json.loads((results / "train_run.json").read_text())
    assert manifest["config"]["paths"] == {
        "data_raw": "data/raw",
        "data_processed": "data/processed",
        "models": "models",
        "results": "results",
    }
    assert config_for_manifest(absolute_config, tmp_path)["paths"]["models"] == "models"


def test_final_history_write_failure_never_publishes_new_artifacts(tmp_path, monkeypatch):
    import common.runs as runs

    results = tmp_path / "results"
    results.mkdir()
    canonical = results / "metrics.csv"
    canonical.write_text("previous")
    write_json = runs._write_json

    def fail_completed_history(path, payload):
        if path.name == "manifest.json" and payload["status"] == "completed":
            raise OSError("cannot finalize history")
        write_json(path, payload)

    monkeypatch.setattr(runs, "_write_json", fail_completed_history)
    with pytest.raises(OSError, match="cannot finalize"):
        with ExperimentRun(tmp_path, results, "train", {"seed": 7}, []) as run:
            artifact = run.directory / "metrics.csv"
            artifact.write_text("new")
            run.publish({artifact: canonical})
    assert canonical.read_text() == "previous"
    assert not (results / "train_run.json").exists()
    manifest = json.loads(next((results / "runs").glob("*/manifest.json")).read_text())
    assert manifest["status"] == "failed"
