"""HTTP API tests with tiny in-memory models (no checkpoints on disk needed)."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app, read_metrics
from api.registry import ModelRegistry
from api.settings import AppSettings
from baselines.tfidf_lr import TfidfLogRegBaseline
from common.config import load_config
from common.interface import PredictProbaModel


def _tiny_sst2(_: Path) -> PredictProbaModel:
    train = pd.DataFrame(
        {
            "text": ["wonderful great movie", "lovely film", "awful terrible movie", "dull film"],
            "label": [1, 1, 0, 0],
        }
    )
    model = TfidfLogRegBaseline(mode="sst2", max_features=50, ngram_range=(1, 1), min_df=1)
    return model.fit(train, label_names={0: "negative", 1: "positive"})


@pytest.fixture
def settings(tmp_path: Path) -> AppSettings:
    config = load_config()
    config["paths"]["results"] = str(tmp_path)
    for item in config["app"]["models"]:
        item["path"] = str(tmp_path / f"{item['id']}.bin") if item["id"] == "tfidf_sst2" else None
    (tmp_path / "tfidf_sst2.bin").touch()
    return AppSettings.from_config(config)


@pytest.fixture
def client(settings: AppSettings) -> TestClient:
    registry = ModelRegistry(settings.models, loaders={"tfidf": _tiny_sst2})
    return TestClient(create_app(settings, registry))


def test_capabilities_lists_stages_and_features(client: TestClient) -> None:
    body = client.get("/api/capabilities").json()
    assert [stage["id"] for stage in body["stages"]] == [1, 2, 3, 4, 5]
    features = {item["id"]: item for item in body["features"]}
    assert features["explorer"]["status"] == "live"
    assert features["method_ig"]["status"] == "locked"


def test_predict_and_explain_tfidf(client: TestClient) -> None:
    predicted = client.post("/api/predict", json={"model_id": "tfidf_sst2", "text": "lovely movie"})
    assert predicted.status_code == 200
    body = predicted.json()
    assert body["labels"] == ["negative", "positive"]
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-6

    explained = client.post(
        "/api/explain",
        json={"model_id": "tfidf_sst2", "method": "linear_weights", "text": "lovely movie"},
    )
    assert explained.status_code == 200
    assert explained.json()["attributions"]


def test_locked_method_returns_conflict_with_stage(client: TestClient) -> None:
    response = client.post(
        "/api/explain", json={"model_id": "tfidf_sst2", "method": "lime", "text": "ok"}
    )
    assert response.status_code == 409
    assert response.json()["detail"]["stage"] == 3


def test_locked_model_returns_conflict(client: TestClient) -> None:
    response = client.post("/api/predict", json={"model_id": "distilbert_sst2", "text": "ok"})
    assert response.status_code == 409


def test_method_not_applicable_to_family(client: TestClient) -> None:
    response = client.post(
        "/api/explain", json={"model_id": "tfidf_sst2", "method": "ig", "text": "ok"}
    )
    assert response.status_code == 400


def test_missing_checkpoint_returns_train_hint(client: TestClient) -> None:
    response = client.post(
        "/api/predict",
        json={"model_id": "tfidf_snli_pair", "premise": "a man", "hypothesis": "a person"},
    )
    assert response.status_code == 503
    assert "train_baselines" in response.json()["detail"]


def test_snli_requires_premise_for_pair_model(client: TestClient) -> None:
    response = client.post(
        "/api/predict", json={"model_id": "tfidf_snli_pair", "hypothesis": "a person"}
    )
    assert response.status_code == 422


def test_read_metrics_parses_model_names(tmp_path: Path) -> None:
    (tmp_path / "baseline_metrics.csv").write_text(
        "model,split,accuracy,f1_macro,f1_weighted,n\n"
        "snli_hypothesis_only_tfidf_lr,test,0.6,0.6,0.6,10\n",
        encoding="utf-8",
    )
    (tmp_path / "bilstm_metrics.csv").write_text(
        "model,split,accuracy,f1_macro,f1_weighted,n\nsst2_bilstm,val,0.9,0.9,0.9,5\n",
        encoding="utf-8",
    )
    rows = read_metrics(tmp_path)
    assert [(row.task, row.family, row.hypothesis_only) for row in rows] == [
        ("snli", "tfidf", True),
        ("sst2", "bilstm", False),
    ]


def test_metrics_preserve_run_provenance(tmp_path: Path) -> None:
    (tmp_path / "baseline_metrics.csv").write_text(
        "model,split,accuracy,f1_macro,f1_weighted,n,run_id\n"
        "sst2_tfidf_lr,test,0.8,0.8,0.8,10,run-example\n",
        encoding="utf-8",
    )
    assert read_metrics(tmp_path)[0].run_id == "run-example"


def test_registry_reloads_a_replaced_checkpoint(settings: AppSettings):
    path = settings.models["tfidf_sst2"].path
    assert path is not None
    registry = ModelRegistry(settings.models, loaders={"tfidf": _tiny_sst2})
    first = registry.get("tfidf_sst2")
    assert registry.get("tfidf_sst2") is first
    replacement = path.with_suffix(".new")
    replacement.write_bytes(b"new checkpoint")
    replacement.replace(path)
    assert registry.get("tfidf_sst2") is not first
