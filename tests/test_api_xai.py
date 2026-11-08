"""Exercise the HTTP boundary using a real local Transformer and real explainers."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.registry import ModelRegistry
from api.settings import AppSettings
from common.config import load_config
from tests.test_transformer import tiny_wrapper


@pytest.fixture
def neural_client(tmp_path):
    wrapper = tiny_wrapper()
    wrapper.run_id = "tiny-own-training-42"
    path = tmp_path / "checkpoint"
    wrapper.save(path)
    config = load_config()
    for feature in config["app"]["features"]:
        if feature["id"].startswith("method_") or feature["id"].startswith("model_distilbert"):
            feature["status"] = "live"
    for model in config["app"]["models"]:
        if model["id"] == "distilbert_sst2":
            model["path"] = str(path)
    settings = AppSettings.from_config(config)
    return TestClient(create_app(settings, ModelRegistry(settings.models)))


def test_transformer_prediction_uses_local_checkpoint_and_class_names(neural_client):
    result = neural_client.post(
        "/api/predict", json={"model_id": "distilbert_sst2", "text": "a good film"}
    )
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["labels"] == ["negative", "positive"]
    assert sum(data["probabilities"]) == pytest.approx(1)
    assert data["run_id"] == "tiny-own-training-42"


@pytest.mark.parametrize(
    "method", ["ig", "grad_x_input", "occlusion", "random", "lime", "shap", "attention_rollout"]
)
def test_real_neural_explanations_preserve_labels_offsets_and_top_k(neural_client, method):
    text = "a good film"
    result = neural_client.post(
        "/api/explain",
        json={"model_id": "distilbert_sst2", "text": text, "method": method, "top_k": 2},
    )
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["predicted_label"] in {"negative", "positive"}
    assert data["run_id"] == "tiny-own-training-42"
    assert 0 < len(data["attributions"]) <= 2
    for a in data["attributions"]:
        assert a["kind"] == "token" and a["segment"] == "text"
        assert text[a["start"] : a["end"]] == a["word"]
        assert np.isfinite(a["importance"])


def test_own_sst2_transformers_are_enabled_by_default():
    settings = AppSettings.from_config(load_config())
    for seed in (42, 43, 44):
        name = "distilbert_sst2" if seed == 42 else f"distilbert_sst2_seed{seed}"
        model = settings.models[name]
        assert settings.is_live(model.feature)
        assert model.path is not None and "results/experiments/" in str(model.path)
        assert str(seed) in model.title


def test_registry_refreshes_changed_files_inside_checkpoint(tmp_path):
    import json

    from api.settings import ModelSpec

    path = tmp_path / "checkpoint"
    tiny_wrapper().save(path)
    spec = ModelSpec("own", "sst2", "distilbert", "model_distilbert_sst2", "Own", path, "")
    registry = ModelRegistry({"own": spec})
    first = registry.get("own")
    metadata = path / "xai_wrapper.json"
    data = json.loads(metadata.read_text())
    data["run_id"] = "replacement-run"
    metadata.write_text(json.dumps(data))
    assert registry.get("own") is not first
    assert registry.get("own").run_id == "replacement-run"


def test_input_coverage_is_serialized_with_model_operations(tmp_path):
    path = tmp_path / "checkpoint"
    wrapper = tiny_wrapper()
    wrapper.save(path)
    config = load_config()
    for feature in config["app"]["features"]:
        if feature["id"] == "model_distilbert_sst2":
            feature["status"] = "live"
    for model in config["app"]["models"]:
        if model["id"] == "distilbert_sst2":
            model["path"] = str(path)
    settings = AppSettings.from_config(config)
    registry = ModelRegistry(settings.models, loaders={"distilbert": lambda _: wrapper})
    coverage = wrapper.input_coverage

    def checked_coverage(texts):
        assert registry.operation_lock("distilbert_sst2").locked(), "Tokenizer escaped model lock"
        return coverage(texts)

    wrapper.input_coverage = checked_coverage
    client = TestClient(create_app(settings, registry))
    result = client.post(
        "/api/predict", json={"model_id": "distilbert_sst2", "text": "a good film"}
    )
    assert result.status_code == 200


@pytest.mark.parametrize("damage", ["empty", "corrupt_metadata"])
def test_unusable_checkpoint_returns_unavailable_instead_of_server_error(tmp_path, damage):
    config = load_config()
    path = tmp_path / "checkpoint"
    if damage == "empty":
        path.mkdir()
    else:
        tiny_wrapper().save(path)
        (path / "xai_wrapper.json").write_text("invalid JSON")
    for model in config["app"]["models"]:
        if model["id"] == "distilbert_sst2":
            model["path"] = str(path)
    settings = AppSettings.from_config(config)
    registry = ModelRegistry(settings.models)
    if damage == "empty":
        assert not registry.is_available("distilbert_sst2")
    client = TestClient(create_app(settings, registry), raise_server_exceptions=False)
    result = client.post("/api/predict", json={"model_id": "distilbert_sst2", "text": "good film"})
    assert result.status_code == 503, result.text


_OTHER_DATASETS = [
    ("snli", "distilbert_snli", {"premise": "a good film", "hypothesis": "a film"}),
    ("polemo2", "herbert_polemo2", {"text": "kot śpi."}),
    ("cdsc_e", "herbert_cdsc_e", {"premise": "kot śpi.", "hypothesis": "kot."}),
]


@pytest.fixture(params=_OTHER_DATASETS, ids=lambda row: row[0])
def en_pl_client(request, tmp_path):
    dataset, model_id, payload = request.param
    wrapper = tiny_wrapper(dataset, max_len=30)
    wrapper.run_id = f"own-{dataset}-42"
    path = tmp_path / "checkpoint"
    wrapper.save(path)
    config = load_config()
    for item in config["app"]["models"]:
        if item["id"] == model_id:
            item["path"] = str(path)
    settings = AppSettings.from_config(config)
    client = TestClient(create_app(settings, ModelRegistry(settings.models)))
    return client, dataset, model_id, payload


def test_en_pl_predictions_preserve_canonical_labels(en_pl_client):
    from common.tasks import get_dataset

    client, dataset, model_id, payload = en_pl_client
    result = client.post("/api/predict", json={"model_id": model_id, **payload})
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["dataset_id"] == dataset
    assert data["labels"] == list(get_dataset(dataset).labels)
    assert data["run_id"] == f"own-{dataset}-42"
    assert sum(data["probabilities"]) == pytest.approx(1)


@pytest.mark.parametrize(
    "method", ["ig", "grad_x_input", "occlusion", "random", "lime", "shap", "attention_rollout"]
)
def test_en_pl_explanations_keep_segments_and_unicode_offsets(en_pl_client, method):
    from common.tasks import get_dataset

    client, dataset, model_id, payload = en_pl_client
    result = client.post(
        "/api/explain", json={"model_id": model_id, "method": method, "top_k": 100, **payload}
    )
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["predicted_label"] in get_dataset(dataset).labels
    assert data["run_id"] == f"own-{dataset}-42"
    seen = set()
    for item in data["attributions"]:
        segment = item["segment"]
        assert segment in payload
        assert payload[segment][item["start"] : item["end"]] == item["word"]
        assert np.isfinite(item["importance"])
        seen.add(segment)
    assert seen == set(payload)


def test_all_own_transformer_seeds_have_distinct_local_checkpoints():
    settings = AppSettings.from_config(load_config())
    models = [
        model for model in settings.models.values() if model.family in {"distilbert", "herbert"}
    ]
    assert len(models) == 12
    assert len({model.path for model in models}) == 12
    assert all(settings.is_live(model.feature) for model in models)
    assert all(model.path and "results/experiments/" in str(model.path) for model in models)
