"""Exercise the real training entry points on small, isolated datasets."""

import copy
import importlib
import json

import pandas as pd
import pytest

from common.config import load_config


@pytest.fixture
def tiny_config(tmp_path):
    config = copy.deepcopy(load_config())
    config["paths"] = {key: str(tmp_path / key) for key in config["paths"]}
    config["baselines"]["defaults"] = {
        mode: {"max_features": 50, "ngram_range": [1, 1], "min_df": 1}
        for mode in ("sst2", "snli_pair", "snli_hypothesis")
    }
    config["baselines"]["tuning"] = {
        "enabled": True,
        "C": [1.0],
        "ngram_range": [[1, 1]],
        "max_features": [50],
    }
    config["baselines"]["examples"] = {
        "sst2": {"curated": ["lovely movie"]},
        "snli": {"from_test": {"split": "test", "n": 0}},
    }
    config["bilstm"]["defaults"].update(
        {
            "embed_dim": 4,
            "hidden_size": 4,
            "epochs": 1,
            "batch_size": 6,
            "min_freq": 1,
        }
    )
    config["bilstm"]["tuning"] = {
        "enabled": True,
        "epochs": 1,
        "embed_dim": [4],
        "hidden_size": [4],
        "dropout": [0.0],
        "lr": [0.01],
    }
    from pathlib import Path

    processed = Path(config["paths"]["data_processed"])
    for task in ("sst2", "snli"):
        directory = processed / task
        directory.mkdir(parents=True)
        for split in ("train", "val", "test"):
            if task == "sst2":
                frame = pd.DataFrame(
                    {
                        "text": [
                            f"{split} {i} " + ("lovely film" if i % 2 else "awful film")
                            for i in range(12)
                        ],
                        "label": [i % 2 for i in range(12)],
                    }
                )
            else:
                frame = pd.DataFrame(
                    {
                        "premise": [f"{split} person {i}" for i in range(12)],
                        "hypothesis": [
                            f"{split} " + ["person walks", "person rests", "nobody outside"][i % 3]
                            for i in range(12)
                        ],
                        "label": [i % 3 for i in range(12)],
                    }
                )
            frame.to_parquet(directory / f"{split}.parquet", index=False)
    return config


@pytest.mark.parametrize(
    "script,kind,metrics",
    [
        ("train_baselines", "baseline_train", "baseline_metrics.csv"),
        ("train_bilstm", "bilstm_train", "bilstm_metrics.csv"),
        ("tune_baselines", "baseline_tuning", None),
        ("tune_bilstm", "bilstm_tuning", None),
    ],
)
def test_entrypoint_publishes_versioned_artifacts(tiny_config, monkeypatch, script, kind, metrics):
    from pathlib import Path

    module = importlib.import_module(f"scripts.{script}")
    monkeypatch.setattr(module, "load_config", lambda: tiny_config)
    monkeypatch.setattr("sys.argv", [script])
    module.main()
    results = Path(tiny_config["paths"]["results"])
    manifest = json.loads((results / f"{kind}_run.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["inputs"]
    if metrics:
        frame = pd.read_csv(results / metrics)
        assert set(frame.run_id) == {manifest["run_id"]}
        artifact = results / "runs" / manifest["run_id"] / "results" / metrics
        assert artifact.read_bytes() == (results / metrics).read_bytes()
        from baselines.tfidf_lr import TfidfLogRegBaseline
        from neural.bilstm import BiLSTMPredictProba

        models = Path(tiny_config["paths"]["models"])
        model = (
            TfidfLogRegBaseline.load(models / "baselines/sst2_tfidf_lr.joblib")
            if script == "train_baselines"
            else BiLSTMPredictProba.load(models / "bilstm/sst2.pt")
        )
        assert model.run_id == manifest["run_id"]
    else:
        payload = json.loads((results / f"{kind}.json").read_text())
        assert payload["run_id"] == manifest["run_id"]
        assert payload["data_fingerprints"]


@pytest.mark.parametrize("script", ["tune_baselines", "tune_bilstm"])
def test_disabled_tuning_exits_without_creating_a_run(tiny_config, monkeypatch, script):
    from pathlib import Path

    key = "baselines" if script == "tune_baselines" else "bilstm"
    tiny_config[key]["tuning"]["enabled"] = False
    module = importlib.import_module(f"scripts.{script}")
    monkeypatch.setattr(module, "load_config", lambda: tiny_config)
    monkeypatch.setattr("sys.argv", [script])
    module.main()
    assert not (Path(tiny_config["paths"]["results"]) / "runs").exists()


def test_bilstm_tuning_accepts_one_task_without_other_task_data(tiny_config, monkeypatch):
    import shutil
    from pathlib import Path

    module = importlib.import_module("scripts.tune_bilstm")
    processed = Path(tiny_config["paths"]["data_processed"])
    shutil.rmtree(processed / "snli")
    monkeypatch.setattr(module, "load_config", lambda: tiny_config)
    monkeypatch.setattr("sys.argv", ["tune_bilstm", "--tasks", "sst2"])
    module.main()
    payload = json.loads((Path(tiny_config["paths"]["results"]) / "bilstm_tuning.json").read_text())
    assert set(payload["models"]) == {"sst2_bilstm"}
    assert len(payload["data_fingerprints"]) == 2


@pytest.mark.parametrize("script", ["train_baselines", "train_bilstm"])
def test_training_loader_rejects_leaking_data(tiny_config, script):
    from pathlib import Path

    module = importlib.import_module(f"scripts.{script}")
    directory = Path(tiny_config["paths"]["data_processed"]) / "sst2"
    (directory / "val.parquet").write_bytes((directory / "train.parquet").read_bytes())
    with pytest.raises(ValueError, match="leakage"):
        module._load_parquet_splits(directory)
