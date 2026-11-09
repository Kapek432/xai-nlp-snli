"""Comparison uses one real model snapshot, fixed class and complete word scores."""

from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.registry import ModelRegistry
from api.settings import AppSettings
from common.config import load_config
from tests.test_api import _tiny_sst2
from tests.test_transformer import tiny_wrapper


@pytest.fixture
def comparison_factory(tmp_path):
    def build(dataset="sst2"):
        wrapper = tiny_wrapper(dataset, max_len=30)
        wrapper.run_id = f"own-{dataset}-42"
        path = tmp_path / dataset
        wrapper.save(path)
        baseline = tmp_path / "tfidf.joblib"
        _tiny_sst2(baseline).save(baseline)
        config = load_config()
        model_id = "distilbert_sst2" if dataset == "sst2" else "herbert_cdsc_e"
        for item in config["app"]["models"]:
            if item["id"] == model_id:
                item["path"] = str(path)
            if item["id"] == "tfidf_sst2":
                item["path"] = str(baseline)
        settings = AppSettings.from_config(config)
        registry = ModelRegistry(settings.models)
        return TestClient(create_app(settings, registry)), settings, model_id

    return build


def test_comparison_uses_same_run_target_and_all_words(comparison_factory):
    client, _, model_id = comparison_factory()
    methods = ["ig", "grad_x_input", "occlusion", "random", "lime", "shap", "attention_rollout"]
    response = client.post(
        "/api/compare", json={"model_id": model_id, "text": "a good film", "methods": methods}
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["prediction"]["run_id"] == "own-sst2-42"
    assert data["input"]["text"] == "a good film"
    assert [row["method"] for row in data["methods"]] == methods
    for row in data["methods"]:
        assert row["error"] is None and row["faithfulness_error"] is None
        explanation = row["explanation"]
        assert explanation["run_id"] == data["prediction"]["run_id"]
        assert explanation["target_index"] == data["prediction"]["predicted_index"]
        assert explanation["predicted_label"] == data["prediction"]["predicted_label"]
        assert len(explanation["attributions"]) == 3
        assert [p["k_percent"] for p in row["faithfulness"]] == [1, 5, 10, 20, 50]
        assert all(p["visible_n"] == 3 and p["removal"] == "delete" for p in row["faithfulness"])
        assert all(
            np.isfinite(p[key])
            for p in row["faithfulness"]
            for key in ("comprehensiveness", "sufficiency")
        )
    assert data["methods"][0]["explanation"]["parameters"]["n_steps"] == 50
    assert data["methods"][4]["explanation"]["parameters"]["num_samples"] == 500


def test_comparison_nli_preserves_both_unicode_segments(comparison_factory):
    client, _, model_id = comparison_factory("cdsc_e")
    text = {"premise": "kot śpi.", "hypothesis": "kot."}
    response = client.post(
        "/api/compare",
        json={
            "model_id": model_id,
            "methods": ["grad_x_input", "random"],
            "removal": "mask",
            **text,
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["removal"] == "mask"
    for row in data["methods"]:
        assert row["error"] is None
        assert row["faithfulness_error"] is None
        assert len(row["faithfulness"]) == 5
        assert all(
            point["removal"] == "mask"
            and point["target_index"] == data["prediction"]["predicted_index"]
            for point in row["faithfulness"]
        )
        attrs = row["explanation"]["attributions"]
        assert {a["segment"] for a in attrs} == set(text)
        assert all(text[a["segment"]][a["start"] : a["end"]] == a["word"] for a in attrs)


@pytest.mark.parametrize(
    "methods,status",
    [
        ([], 422),
        (["random"] * 9, 422),
        (["random", "random"], 400),
        (["missing"], 404),
        (["linear_weights"], 400),
    ],
)
def test_comparison_rejects_invalid_method_lists(comparison_factory, methods, status):
    client, _, model_id = comparison_factory()
    result = client.post(
        "/api/compare", json={"model_id": model_id, "text": "good film", "methods": methods}
    )
    assert result.status_code == status, result.text


def test_comparison_handles_one_failed_method_without_losing_others(
    comparison_factory, monkeypatch
):
    from api import comparison

    original = comparison.explain_interactive
    targets = []

    def fail_one(model, item, method, *, target):
        targets.append(target)
        if method == "lime":
            raise ValueError("intentional method failure")
        return original(model, item, method, target=target)

    monkeypatch.setattr(comparison, "explain_interactive", fail_one)
    client, _, model_id = comparison_factory()
    result = client.post(
        "/api/compare",
        json={
            "model_id": model_id,
            "text": "good film",
            "methods": ["random", "lime", "grad_x_input"],
        },
    )
    assert result.status_code == 200
    data = result.json()
    assert targets == [data["prediction"]["predicted_index"]] * 3
    assert data["methods"][0]["explanation"]
    assert "intentional method failure" in data["methods"][1]["error"]
    assert data["methods"][1]["explanation"] is None
    assert data["methods"][2]["explanation"]


def test_feature_gates_and_optional_faithfulness(comparison_factory, monkeypatch):
    from api import comparison

    client, settings, model_id = comparison_factory()
    settings.features["faithfulness_preview"] = replace(
        settings.features["faithfulness_preview"], status="locked"
    )
    body = {"model_id": model_id, "text": "good film", "methods": ["random"]}
    assert client.post("/api/compare", json=body).status_code == 409

    def forbidden(*args, **kwargs):
        raise AssertionError("Unrequested faithfulness work")

    monkeypatch.setattr(comparison, "evaluate_faithfulness", forbidden)
    result = client.post("/api/compare", json={**body, "include_faithfulness": False})
    assert result.status_code == 200
    assert result.json()["methods"][0]["faithfulness"] == []
    settings.features["method_comparison"] = replace(
        settings.features["method_comparison"], status="locked"
    )
    assert (
        client.post("/api/compare", json={**body, "include_faithfulness": False}).status_code == 409
    )


def test_linear_features_are_not_passed_to_word_faithfulness(comparison_factory):
    client, _, _ = comparison_factory()
    result = client.post(
        "/api/compare",
        json={
            "model_id": "tfidf_sst2",
            "text": "good film",
            "methods": ["linear_weights", "random"],
        },
    )
    assert result.status_code == 200, result.text
    rows = result.json()["methods"]
    assert rows[0]["explanation"] and rows[0]["error"] is None
    assert rows[0]["faithfulness"] == [] and rows[0]["faithfulness_error"]
    assert len(rows[1]["faithfulness"]) == 5


def test_linear_explanations_preserve_the_public_method_identifier(comparison_factory):
    client, _, _ = comparison_factory()
    body = {"model_id": "tfidf_sst2", "text": "lovely film"}
    result = client.post("/api/explain", json={**body, "method": "linear_weights"})
    assert result.status_code == 200
    assert result.json()["method"] == "linear_weights"
    compared = client.post("/api/compare", json={**body, "methods": ["linear_weights"]})
    assert compared.json()["methods"][0]["explanation"]["method"] == "linear_weights"
