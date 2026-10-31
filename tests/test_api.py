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
    # This fixture explicitly exercises feature gating, independently of live defaults.
    for feature in config["app"]["features"]:
        if feature["id"] in {"method_ig", "method_lime", "model_distilbert", "model_herbert"}:
            feature["status"] = "locked"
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
    response = client.post("/api/predict", json={"model_id": "distilbert_snli", "text": "ok"})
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


def test_dataset_catalog_and_legacy_model_metadata(client: TestClient):
    response = client.get("/api/datasets")
    assert response.status_code == 200
    datasets = {row["id"]: row for row in response.json()}
    assert datasets["polemo2"]["language"] == "pl"
    assert datasets["polemo2"]["task_type"] == "sentiment"
    assert datasets["polemo2"]["labels"] == ["negative", "positive", "neutral", "ambiguous"]
    models = {row["id"]: row for row in client.get("/api/models").json()}
    assert models["tfidf_sst2"]["task"] == "sst2"
    assert models["tfidf_sst2"]["dataset_id"] == "sst2"
    assert models["tfidf_sst2"]["language"] == "en"


def test_polish_sentiment_uses_text_input_and_four_labels(tmp_path):
    config = load_config()
    checkpoint = tmp_path / "polish.bin"
    checkpoint.touch()
    config["app"]["models"].append(
        {
            "id": "polish_sentiment",
            "task": "polemo2",
            "family": "tfidf",
            "feature": "model_tfidf",
            "title": "PolEmo",
            "path": str(checkpoint),
        }
    )
    settings = AppSettings.from_config(config)

    def load_polish(_):
        return TfidfLogRegBaseline(mode="text", dataset_id="polemo2", min_df=1).fit(
            pd.DataFrame(
                {
                    "text": ["fatalny lekarz", "świetny hotel", "opis wizyty", "plusy i minusy"],
                    "label": [0, 1, 2, 3],
                }
            ),
            label_names={0: "negative", 1: "positive", 2: "neutral", 3: "ambiguous"},
        )

    client = TestClient(
        create_app(settings, ModelRegistry(settings.models, {"tfidf": load_polish}))
    )
    result = client.post("/api/predict", json={"model_id": "polish_sentiment", "text": "świetny"})
    assert result.status_code == 200
    body = result.json()
    assert body["dataset_id"] == "polemo2"
    assert body["language"] == "pl"
    assert body["task_type"] == "sentiment"
    assert len(body["probabilities"]) == len(body["labels"]) == 4
    assert (
        client.post(
            "/api/predict",
            json={
                "model_id": "polish_sentiment",
                "hypothesis": "To nie jest wejście sentymentu",
            },
        ).status_code
        == 422
    )


def test_explicit_metric_metadata_overrides_opaque_model_name(tmp_path):
    (tmp_path / "baseline_metrics.csv").write_text(
        "model,dataset_id,family,hypothesis_only,split,accuracy,f1_macro,f1_weighted,n\n"
        "opaque-model-id,cdsc_e,transformer,false,test,0.8,0.6,0.7,100\n",
        encoding="utf-8",
    )
    row = read_metrics(tmp_path)[0]
    assert row.dataset_id == row.task == "cdsc_e"
    assert row.language == "pl"
    assert row.task_type == "nli"
    assert row.family == "transformer"
    assert not row.hypothesis_only


def test_unknown_model_dataset_rejected_when_loading_config():
    config = load_config()
    config["app"]["models"][0]["task"] = "unknown"
    with pytest.raises(ValueError, match="Unknown dataset"):
        AppSettings.from_config(config)


def test_sentiment_model_cannot_be_hypothesis_only():
    config = load_config()
    config["app"]["models"][0]["hypothesis_only"] = True
    with pytest.raises(ValueError, match="only supported for NLI"):
        AppSettings.from_config(config)


def test_metric_language_cannot_disagree_with_dataset(tmp_path):
    (tmp_path / "baseline_metrics.csv").write_text(
        "model,dataset_id,language,family,split,accuracy,f1_macro,f1_weighted,n\n"
        "model-polski,polemo2,en,tfidf,test,0.8,0.6,0.7,100\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting language"):
        read_metrics(tmp_path)


def test_bilstm_polish_predict_reports_truncation(tmp_path):
    import torch

    from neural.bilstm import BiLSTMClassifier, BiLSTMPredictProba
    from neural.vocab import Vocab

    vocab = Vocab.build([["dobry", "hotel"]], min_freq=1)
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=4,
        hidden_size=4,
        num_layers=1,
        dropout=0,
        n_classes=4,
        pad_id=vocab.pad_id,
    )
    wrapper = BiLSTMPredictProba(
        model=model,
        vocab=vocab,
        mode="text",
        dataset_id="polemo2",
        label_names={0: "negative", 1: "positive", 2: "neutral", 3: "ambiguous"},
        max_len=3,
        device=torch.device("cpu"),
    )
    checkpoint = tmp_path / "polish.pt"
    wrapper.save(checkpoint)
    config = load_config()
    for item in config["app"]["models"]:
        if item["id"] == "bilstm_polemo2":
            item["path"] = str(checkpoint)
    settings = AppSettings.from_config(config)
    client = TestClient(create_app(settings, ModelRegistry(settings.models)))
    result = client.post(
        "/api/predict",
        json={
            "model_id": "bilstm_polemo2",
            "text": "dobry hotel dobry hotel dobry hotel",
        },
    )
    assert result.status_code == 200
    assert result.json()["input_coverage"] == {
        "total_tokens": 6,
        "retained_tokens": 3,
        "truncated": True,
    }
    assert len(result.json()["probabilities"]) == 4


def test_figures_keep_explicit_language_and_dataset_scope(settings: AppSettings):
    from dataclasses import replace

    figures_dir = settings.results_dir / "figures"
    figures_dir.mkdir()
    for name in ("shared.png", "sentiment.png"):
        (figures_dir / name).write_bytes(b"png")
    scoped = replace(
        settings,
        figures=[
            {
                "name": "shared.png",
                "title": "PL comparison",
                "language": "pl",
                "dataset_ids": ["polemo2", "cdsc_e"],
            },
            {
                "name": "sentiment.png",
                "title": "English",
                "language": "en",
                "dataset_ids": ["sst2"],
            },
        ],
    )
    client = TestClient(create_app(scoped, ModelRegistry(scoped.models)))
    rows = client.get("/api/figures").json()
    assert rows[0]["language"] == "pl"
    assert rows[0]["dataset_ids"] == ["polemo2", "cdsc_e"]
    assert rows[1]["dataset_ids"] == ["sst2"]
    assert client.get(rows[0]["url"]).status_code == 200
    assert client.get("/api/figures/not-registered.png").status_code == 404


def test_read_english_majority_metrics_preserves_baseline_scope(tmp_path):
    (tmp_path / "en_majority_metrics.csv").write_text(
        "model,dataset_id,language,task_type,family,hypothesis_only,split,accuracy,"
        "f1_macro,f1_weighted,n,run_id,seed\n"
        "sst2_majority,sst2,en,sentiment,majority,False,test,0.5,0.33,0.33,10,en-analysis,42\n"
    )
    rows = read_metrics(tmp_path)
    assert len(rows) == 1
    assert rows[0].family == "majority" and rows[0].dataset_id == "sst2"
    assert rows[0].run_id == "en-analysis"
