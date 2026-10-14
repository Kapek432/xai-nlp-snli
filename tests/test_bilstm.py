"""Unit and smoke tests for BiLSTM tokenization, vocab, and training."""

from __future__ import annotations

import pandas as pd
import torch

from neural.bilstm import BiLSTMClassifier, BiLSTMPredictProba
from neural.tokenizer import tokenize
from neural.training import train_bilstm
from neural.vocab import Vocab


def test_tokenize_lowercases_and_splits_punct() -> None:
    tokens = tokenize("Hello, World!")
    assert tokens == ["hello", ",", "world", "!"]


def test_vocab_specials_and_unk() -> None:
    vocab = Vocab.build([["good", "movie"], ["good", "film"], ["bad"]], min_freq=2)
    assert vocab.pad_id == 0
    assert vocab.unk_id == 1
    assert vocab.sep_id == 2
    assert "good" in vocab.stoi  # type: ignore[operator]
    assert "movie" not in vocab.stoi  # type: ignore[operator]
    encoded = vocab.encode(["good", "missing"], max_len=10)
    assert encoded[0] == vocab.stoi["good"]  # type: ignore[index]
    assert encoded[1] == vocab.unk_id


def test_bilstm_forward_and_predict_proba_shapes() -> None:
    vocab = Vocab.build([["a", "b"], ["a", "c"], ["b", "c"]], min_freq=1)
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=16,
        hidden_size=8,
        num_layers=1,
        dropout=0.0,
        n_classes=2,
        pad_id=vocab.pad_id,
    )
    wrapper = BiLSTMPredictProba(
        model=model,
        vocab=vocab,
        mode="sst2",
        label_names={0: "neg", 1: "pos"},
        max_len=16,
        device=torch.device("cpu"),
    )
    probs = wrapper.predict_proba(["a b", "b c"])
    assert probs.shape == (2, 2)
    assert abs(float(probs.sum(axis=1).mean()) - 1.0) < 1e-5


def test_tune_grid_builds_expected_size() -> None:
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "tune_bilstm.py"
    spec = importlib.util.spec_from_file_location("tune_bilstm", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    base = {
        "embed_dim": 100,
        "hidden_size": 128,
        "num_layers": 1,
        "dropout": 0.3,
        "lr": 0.001,
        "epochs": 8,
        "patience": 2,
        "max_len": 32,
        "batch_size": 8,
        "min_freq": 1,
    }
    tuning = {
        "epochs": 4,
        "patience": 2,
        "embed_dim": [100, 200],
        "hidden_size": [128, 256],
        "lr": [0.001, 0.0005],
        "dropout": [0.2, 0.5],
    }
    grid = module._grid(tuning, base)
    assert len(grid) == 16
    assert all(item["epochs"] == 4 for item in grid)
    assert {item["hidden_size"] for item in grid} == {128, 256}
    assert {item["embed_dim"] for item in grid} == {100, 200}


def test_snli_sep_encoding_and_tiny_train() -> None:
    train = pd.DataFrame(
        {
            "premise": ["a man plays guitar"] * 4 + ["a dog runs outside"] * 4,
            "hypothesis": (
                ["someone makes music"] * 2
                + ["a man is sleeping"] * 2
                + ["an animal moves"] * 2
                + ["a cat sleeps"] * 2
            ),
            "label": [0, 0, 2, 2, 0, 0, 2, 2],
        }
    )
    val = train.copy()
    wrapper, metrics = train_bilstm(
        {"train": train, "val": val},
        mode="snli",
        label_names={0: "entailment", 1: "neutral", 2: "contradiction"},
        hparams={
            "embed_dim": 16,
            "hidden_size": 8,
            "num_layers": 1,
            "dropout": 0.0,
            "max_len": 32,
            "min_freq": 1,
            "batch_size": 4,
            "lr": 0.01,
            "epochs": 2,
            "patience": 2,
        },
        seed=0,
        device=torch.device("cpu"),
    )
    probs = wrapper.predict_proba([("a man plays guitar", "someone makes music")])
    assert probs.shape == (1, 3)
    assert "val" in metrics
    assert metrics["val"].n == len(val)
