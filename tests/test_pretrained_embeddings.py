"""Pretrained initialization integrity and checkpoint compatibility."""

import hashlib

import pandas as pd
import pytest
import torch

from neural.bilstm import BiLSTMPredictProba
from neural.embeddings import initialize_pretrained
from neural.training import train_bilstm
from neural.vocab import Vocab


def config_for(tmp_path, content, kind="glove", language="en", **extra):
    path = tmp_path / "vectors.txt"
    path.write_text(content, encoding="utf-8")
    return dict(
        kind=kind,
        language=language,
        path=str(path),
        source="local-test-fixture",
        version="fixture-v1",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        **extra,
    )


@pytest.mark.parametrize(
    "kind,language,text",
    [
        ("glove", "en", "good 1 2\nother 3 4\n"),
        ("fasttext", "pl", "2 2\nżółw 1 2\nother 3 4\n"),
    ],
)
def test_dictionary_alignment_coverage_and_specials(tmp_path, kind, language, text):
    token = "good" if language == "en" else "żółw"
    vocab = Vocab.build([["missing", token]], min_freq=1)
    original = torch.arange(len(vocab) * 2, dtype=torch.float32).reshape(-1, 2)
    weights = original.clone()
    report = initialize_pretrained(
        weights, vocab, config_for(tmp_path, text, kind, language), language=language
    )
    assert weights[vocab.stoi[token]].tolist() == [1, 2]
    assert weights[vocab.pad_id].tolist() == [0, 0]
    for word in ("missing", vocab.UNK, vocab.SEP):
        assert torch.equal(weights[vocab.stoi[word]], original[vocab.stoi[word]])
    assert (report["matched_types"], report["oov_types"], report["type_coverage"]) == (1, 1, 0.5)
    assert report["subword"] is False


@pytest.mark.parametrize(
    "text,kind",
    [
        ("good 1\n", "glove"),
        ("good nan 2\n", "glove"),
        ("good 1 2\ngood 3 4\n", "glove"),
        ("2 2\ngood 1 2\n", "fasttext"),
        ("good 1 2\n", "fasttext"),
        ("", "glove"),
    ],
)
def test_invalid_file_is_atomic(tmp_path, text, kind):
    vocab = Vocab.build([["good"]], min_freq=1)
    weights = torch.randn(len(vocab), 2)
    before = weights.clone()
    with pytest.raises(ValueError):
        initialize_pretrained(weights, vocab, config_for(tmp_path, text, kind), language="en")
    assert torch.equal(weights, before)


def test_hash_and_language_fail_without_modifying_weights(tmp_path):
    vocab = Vocab.build([["good"]], min_freq=1)
    weights = torch.randn(len(vocab), 2)
    before = weights.clone()
    config = config_for(tmp_path, "good 1 2\n")
    with pytest.raises(ValueError, match="language|GloVe"):
        initialize_pretrained(weights, vocab, config, language="pl")
    config["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        initialize_pretrained(weights, vocab, config, language="en")
    assert torch.equal(weights, before)


@pytest.mark.parametrize("trainable", [True, False])
def test_training_roundtrip_and_attribution_with_pretrained(tmp_path, trainable):
    frame = pd.DataFrame({"text": ["good movie", "bad movie"] * 2, "label": [1, 0] * 2})
    config = config_for(tmp_path, "good 1 2\nbad -1 -2\n", trainable=trainable)
    wrapper, metrics = train_bilstm(
        {"train": frame, "val": frame},
        mode="sst2",
        label_names={0: "neg", 1: "pos"},
        hparams=dict(
            embed_dim=2,
            hidden_size=3,
            num_layers=1,
            dropout=0,
            epochs=1,
            batch_size=2,
            min_freq=1,
            pretrained_embedding=config,
        ),
        seed=42,
        device=torch.device("cpu"),
    )
    assert metrics["val"].n == 4
    expected = torch.tensor([1.0, 2.0])
    assert (
        torch.equal(wrapper.model.embedding.weight[wrapper.vocab.stoi["good"]], expected)
        != trainable
    )
    assert wrapper.embedding_metadata["type_coverage"] == pytest.approx(2 / 3)
    assert torch.count_nonzero(wrapper.model.embedding.weight[wrapper.vocab.pad_id]) == 0
    path = tmp_path / "model.pt"
    wrapper.save(path)
    loaded = BiLSTMPredictProba.load(path)
    assert loaded.embedding_metadata == wrapper.embedding_metadata
    assert loaded.model.embedding.weight.requires_grad == trainable
    assert (wrapper.predict_proba(["good movie"]) == loaded.predict_proba(["good movie"])).all()
    batch = loaded.encode_for_attribution(["good movie"])
    embedded, _ = loaded.attribution_embeddings(batch)
    embedded.requires_grad_(True)
    grad = torch.autograd.grad(loaded.attribution_logits(embedded, batch)[0, 1], embedded)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    # Actual legacy payload: no new model or wrapper metadata.
    payload = torch.load(path, weights_only=False)
    payload.pop("embedding_metadata")
    payload["model_config"].pop("embedding_trainable")
    torch.save(payload, path)
    legacy = BiLSTMPredictProba.load(path)
    assert legacy.embedding_metadata == {"kind": "scratch"}
    assert legacy.model.embedding.weight.requires_grad
