"""Real tiny fine-tunings verify validation selection and fixed class schemas."""

import pandas as pd
import pytest
import torch

from neural.transformer_training import evaluate_transformer, fit_transformer
from tests.test_transformer import tiny_wrapper


def frames(dataset="sst2"):
    classes = 4 if dataset == "polemo2" else (3 if dataset in {"snli", "cdsc_e"} else 2)
    result = {}
    for split in ["train", "val", "test"]:
        labels = [i % classes for i in range(classes * 2)]
        if dataset in {"snli", "cdsc_e"}:
            result[split] = pd.DataFrame(
                {
                    "premise": [f"{split} kot {i}" for i in range(len(labels))],
                    "hypothesis": [f"{split} film {i}" for i in range(len(labels))],
                    "label": labels,
                }
            )
        else:
            result[split] = pd.DataFrame(
                {"text": [f"{split} good film {i}" for i in range(len(labels))], "label": labels}
            )
    return result


def hparams():
    return {
        "epochs": 2,
        "patience": 2,
        "batch_size": 2,
        "gradient_accumulation": 2,
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "warmup_ratio": 0.0,
        "max_grad_norm": 1.0,
        "max_len": 12,
        "selection_metric": "f1_macro",
    }


@pytest.mark.parametrize("dataset", ["sst2", "snli", "polemo2", "cdsc_e"])
def test_real_training_and_checkpoint_roundtrip(dataset, tmp_path):
    initial = tiny_wrapper(dataset)
    before = {k: v.detach().clone() for k, v in initial.model.state_dict().items()}
    fitted, report = fit_transformer(
        initial.model,
        initial.tokenizer,
        frames(dataset),
        dataset_id=dataset,
        hparams=hparams(),
        seed=42,
        run_id="tiny-training",
        device=torch.device("cpu"),
    )
    assert fitted.checkpoint_role == "fine_tuned" and fitted.run_id == "tiny-training"
    assert 1 <= report["best_epoch"] <= 2
    assert report["selection_split"] == "val"
    assert any(not torch.equal(before[k], v) for k, v in fitted.model.state_dict().items())
    metrics = evaluate_transformer(fitted, frames(dataset)["test"])
    assert metrics["n"] == len(frames(dataset)["test"])
    assert len(metrics["confusion_matrix"]) == len(fitted.label_names)
    fitted.save(tmp_path / "trained")
    restored = type(fitted).load(tmp_path / "trained")
    assert restored.checkpoint_role == "fine_tuned" and restored.run_id == "tiny-training"


@pytest.mark.parametrize("validation_scores", [[0.8, 0.3, 0.2], [0.8, 0.8, 0.8]])
def test_best_validation_checkpoint_is_restored_instead_of_last_epoch(
    monkeypatch, validation_scores
):
    import neural.transformer_training as module

    initial = tiny_wrapper()
    snapshots = []
    scores = iter(validation_scores)

    def controlled_validation(wrapper, frame):
        snapshots.append({k: v.detach().clone() for k, v in wrapper.model.state_dict().items()})
        score = next(scores)
        return {"accuracy": score, "f1_macro": score, "f1_weighted": score, "n": len(frame)}

    monkeypatch.setattr(module, "evaluate_transformer", controlled_validation)
    parameters = hparams()
    parameters.update(epochs=5, patience=2)
    fitted, report = fit_transformer(
        initial.model,
        initial.tokenizer,
        frames(),
        dataset_id="sst2",
        hparams=parameters,
        seed=42,
        run_id="best-checkpoint",
        device=torch.device("cpu"),
    )
    assert report["best_epoch"] == 1 and len(report["history"]) == 3
    assert all(torch.equal(v, snapshots[0][k]) for k, v in fitted.model.state_dict().items())
    assert any(not torch.equal(v, snapshots[-1][k]) for k, v in fitted.model.state_dict().items())


def test_fit_never_reads_or_evaluates_the_test_split(monkeypatch):
    initial = tiny_wrapper()
    data = frames()

    class Forbidden:
        def __getattribute__(self, name):
            raise AssertionError("Test split accessed during fit")

    data["test"] = Forbidden()
    fitted, report = fit_transformer(
        initial.model,
        initial.tokenizer,
        data,
        dataset_id="sst2",
        hparams=hparams(),
        seed=42,
        run_id="no-test-leak",
        device=torch.device("cpu"),
    )
    assert report["selection_split"] == "val" and fitted.run_id == "no-test-leak"


@pytest.mark.parametrize(
    "options",
    [
        {"learning_rate": 0},
        {"gradient_accumulation": 0},
        {"epochs": 0},
        {"patience": 0},
        {"warmup_ratio": 2},
        {"selection_metric": "test_accuracy"},
    ],
)
def test_invalid_hyperparameters_fail_before_training(options):
    initial = tiny_wrapper()
    parameters = hparams()
    parameters.update(options)
    with pytest.raises(ValueError):
        fit_transformer(
            initial.model,
            initial.tokenizer,
            frames(),
            dataset_id="sst2",
            hparams=parameters,
            seed=42,
            run_id="invalid",
            device=torch.device("cpu"),
        )


def test_partial_accumulation_group_matches_a_single_effective_batch():
    data = frames()
    extra = data["train"].iloc[[0]].copy()
    extra.loc[:, "text"] = "additional unique training row"
    data["train"] = pd.concat([data["train"], extra], ignore_index=True)
    models = []
    for batch, accum in [(2, 3), (5, 1)]:
        wrapper = tiny_wrapper()
        parameters = hparams()
        parameters.update(epochs=1, batch_size=batch, gradient_accumulation=accum, weight_decay=0.0)
        fitted, report = fit_transformer(
            wrapper.model,
            wrapper.tokenizer,
            data,
            dataset_id="sst2",
            hparams=parameters,
            seed=42,
            run_id="accumulation",
            device=torch.device("cpu"),
        )
        assert report["optimizer_updates"] == 1
        models.append(fitted.model)
    for key, value in models[0].state_dict().items():
        torch.testing.assert_close(value, models[1].state_dict()[key], atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
@pytest.mark.parametrize("dataset", ["sst2", "polemo2"])
def test_cuda_training_smoke(dataset):
    wrapper = tiny_wrapper(dataset)
    parameters = hparams()
    parameters["epochs"] = 1
    fitted, report = fit_transformer(
        wrapper.model,
        wrapper.tokenizer,
        frames(dataset),
        dataset_id=dataset,
        hparams=parameters,
        seed=42,
        run_id="cuda-training-smoke",
        device=torch.device("cuda"),
    )
    assert next(fitted.model.parameters()).is_cuda
    assert report["optimizer_updates"] > 0 and report["device"] == "cuda"
    assert all(torch.isfinite(p).all() for p in fitted.model.parameters())
