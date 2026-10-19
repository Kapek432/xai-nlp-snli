"""Polish BiLSTM input/checkpoint and training-publication contracts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from common.config import load_config
from neural.bilstm import BiLSTMClassifier, BiLSTMPredictProba
from neural.training import TextClassDataset, build_vocab_from_frame, train_bilstm


def frame(split="train", n=12):
    return pd.DataFrame(
        {
            "text": [
                f"{split} {i} "
                + ["fatalna wizyta", "świetny hotel", "opis pokoju", "zalety wady"][i % 4]
                for i in range(n)
            ],
            "label": [i % 4 for i in range(n)],
        }
    )


def hparams():
    return {
        "embed_dim": 4,
        "hidden_size": 4,
        "epochs": 1,
        "batch_size": 12,
        "min_freq": 1,
        "max_len": 8,
        "selection_metric": "f1_macro",
    }


def test_polish_text_training_roundtrip_and_coverage(tmp_path):
    labels = {0: "negative", 1: "positive", 2: "neutral", 3: "ambiguous"}
    wrapper, metrics = train_bilstm(
        {"train": frame(), "val": frame("val")},
        mode="text",
        dataset_id="polemo2",
        label_names=labels,
        hparams=hparams(),
        seed=42,
        device=torch.device("cpu"),
    )
    assert metrics["val"].n == 12
    expected = wrapper.predict_proba(["świetny hotel"])
    assert expected.shape == (1, 4)
    assert wrapper.dataset_id == "polemo2"
    assert wrapper.training_history[0]["epoch"] == 1
    assert wrapper.selection_metric == "f1_macro"
    path = tmp_path / "polemo.pt"
    wrapper.save(path)
    loaded = BiLSTMPredictProba.load(path)
    np.testing.assert_allclose(loaded.predict_proba(["świetny hotel"]), expected)
    assert loaded.dataset_id == "polemo2"
    assert loaded.input_coverage(["hotel " * 10])[0] == {
        "total_tokens": 10,
        "retained_tokens": 8,
        "truncated": True,
    }


def test_polish_pair_training_and_inference_encode_identically():
    pairs = pd.DataFrame({"premise": ["pies " * 7], "hypothesis": ["kot " * 7], "label": [0]})
    vocab = build_vocab_from_frame(pairs, mode="pair", min_freq=1)
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=4,
        hidden_size=4,
        num_layers=1,
        dropout=0,
        n_classes=3,
        pad_id=vocab.pad_id,
    )
    wrapper = BiLSTMPredictProba(
        model=model,
        vocab=vocab,
        mode="pair",
        dataset_id="cdsc_e",
        label_names={0: "entailment", 1: "neutral", 2: "contradiction"},
        max_len=8,
        device=torch.device("cpu"),
    )
    dataset = TextClassDataset(pairs, vocab, mode="pair", max_len=8)
    ids, lengths = wrapper._encode_batch([(pairs.premise[0], pairs.hypothesis[0])])
    assert dataset[0]["ids"] == ids[0].tolist()
    assert lengths.tolist() == [8]
    assert (
        wrapper.input_coverage([(pairs.premise[0], pairs.hypothesis[0])])[0]["total_tokens"] == 15
    )


def test_invalid_dataset_mode_and_selection_metric_fail_before_training():
    with pytest.raises(ValueError, match="sentiment"):
        train_bilstm(
            {"train": frame(), "val": frame("val")},
            mode="pair",
            dataset_id="polemo2",
            label_names={0: "negative"},
            hparams=hparams(),
            seed=42,
        )
    with pytest.raises(ValueError, match="selection_metric"):
        train_bilstm(
            {"train": frame(), "val": frame("val")},
            mode="sst2",
            label_names={0: "negative", 1: "positive"},
            hparams={**hparams(), "selection_metric": "test_accuracy"},
            seed=42,
        )


def test_bilstm_run_keeps_tf_idf_and_en_artifacts(tmp_path, monkeypatch):
    from data_io.polemo2 import load_polemo2_splits
    from neural.polish_training import train_polish_bilstm

    labels = [
        "__label__meta_minus_m",
        "__label__meta_plus_m",
        "__label__meta_zero",
        "__label__meta_amb",
    ]
    source = {
        split: {"sentence": frame(split).text.tolist(), "target": labels * 3}
        for split in ("train", "validation", "test")
    }
    monkeypatch.setattr("data_io.polemo2.load_dataset", lambda *a, **k: source)
    config = load_config()
    config["paths"] = {key: str(tmp_path / key) for key in config["paths"]}
    config["bilstm"]["defaults"].update(hparams())
    config["bilstm"]["polemo2"] = {"max_len": 8}
    load_polemo2_splits(revision="a" * 40, processed_dir=config["paths"]["data_processed"])
    results = Path(config["paths"]["results"])
    results.mkdir()
    for name in ("polemo2_baseline_metrics.csv", "bilstm_metrics.csv"):
        (results / name).write_text("existing")
    run_id = train_polish_bilstm(config, "polemo2", device=torch.device("cpu"))
    assert (results / "bilstm_metrics.csv").read_text() == "existing"
    assert (results / "polemo2_baseline_metrics.csv").read_text() == "existing"
    metrics = pd.read_csv(results / "polemo2_bilstm_metrics.csv")
    assert set(metrics.run_id) == {run_id}
    assert set(metrics.dataset_id) == {"polemo2"}
    assert set(metrics.family) == {"bilstm"}
    report = json.loads((results / "polemo2_bilstm_report.json").read_text())
    assert report["selection_metric"] == "f1_macro"
    assert report["history"][0]["epoch"] == 1
    assert report["input_coverage"]["train"]["n"] == 12
    assert len(report["splits"]["test"]["confusion_matrix"]) == 4
    model = BiLSTMPredictProba.load(Path(config["paths"]["models"]) / "bilstm/polemo2.pt")
    assert model.run_id == run_id
