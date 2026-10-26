"""The attribution path preserves predictions, source spans and fixed sequence masks."""

from pathlib import Path

import numpy as np
import pytest
import torch

from neural.bilstm import BiLSTMClassifier, BiLSTMPredictProba
from neural.tokenizer import tokenize
from neural.vocab import Vocab


def wrapper_for(dataset="sst2", *, max_len=5, encoding="balanced_v2"):
    from common.tasks import get_dataset

    spec = get_dataset(dataset)
    torch.manual_seed(7)
    vocab = Vocab.build([tokenize("Żółć dobry film kot śpi pies biega p h")], min_freq=1)
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=6,
        hidden_size=4,
        num_layers=1,
        dropout=0.5,
        n_classes=len(spec.labels),
        pad_id=vocab.pad_id,
    )
    return BiLSTMPredictProba(
        model,
        vocab,
        "text" if spec.task_type == "sentiment" else "pair",
        spec.label_names,
        max_len,
        torch.device("cpu"),
        encoding_version=encoding,
        dataset_id=dataset,
    )


@pytest.mark.parametrize("dataset", ["sst2", "polemo2", "snli", "cdsc_e"])
def test_embedding_forward_matches_prediction_and_propagates_gradients(dataset):
    wrapper = wrapper_for(dataset)
    texts = (
        ["Żółć dobry film", "nieznane"]
        if dataset in {"sst2", "polemo2"}
        else [("kot śpi", "pies biega"), ("", "nieznane")]
    )
    expected = wrapper.predict_proba(texts)
    batch = wrapper.encode_for_attribution(texts)
    embedded, baseline = wrapper.attribution_embeddings(batch)
    embedded = embedded.requires_grad_()
    logits = wrapper.attribution_logits(embedded, batch)
    np.testing.assert_allclose(logits.softmax(-1).detach().numpy(), expected, atol=1e-7)
    gradient = torch.autograd.grad(logits[:, 0].sum(), embedded)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert embedded.shape == baseline.shape
    assert wrapper.model.training is False
    assert wrapper.model.lstm.training is False
    # Inference dropout remains off; explaining does not alter the prediction.
    np.testing.assert_allclose(wrapper.predict_proba(texts), expected, atol=1e-7)


def test_offsets_and_unknown_words_are_retained_and_padding_is_structural():
    wrapper = wrapper_for(max_len=3)
    batch = wrapper.encode_for_attribution(["😀 Żółć film niewidziany", "İ"])
    assert [[None if w is None else w.text for w in row] for row in batch.token_words] == [
        ["😀", "Żółć", "film"],
        ["İ", None, None],
    ]
    assert batch.token_words[0][1].start == 2
    assert batch.special_mask.tolist() == [[False, False, False], [False, True, True]]
    assert batch.attention_mask.tolist() == [[True, True, True], [True, False, False]]
    assert batch.coverage[0]["truncated"] is True
    assert batch.coverage[0]["retained_tokens"] == 3
    assert batch.coverage[1]["total_tokens"] == 1


@pytest.mark.parametrize("encoding", ["balanced_v2", "legacy_v1"])
def test_pair_span_allocation_uses_the_checkpoint_encoding(encoding):
    wrapper = wrapper_for("snli", max_len=8, encoding=encoding)
    pair = ("p", "h h h h h h h")
    batch = wrapper.encode_for_attribution([pair])
    ids, lengths = wrapper._encode_batch([pair])
    assert torch.equal(batch.input_ids, ids)
    assert torch.equal(batch.lengths, lengths)
    retained_h = 6 if encoding == "balanced_v2" else 3
    assert [w.segment for w in batch.token_words[0] if w is not None] == (
        ["premise"] + ["hypothesis"] * retained_h
    )
    assert batch.token_words[0][1] is None
    assert batch.special_mask[0, 1]
    assert batch.coverage[0]["retained_tokens"] == retained_h + 2


def test_pad_baseline_keeps_separator_and_original_masks():
    wrapper = wrapper_for("snli")
    batch = wrapper.encode_for_attribution([("kot", "pies"), ("p", "")])
    actual, baseline = wrapper.attribution_embeddings(batch)
    assert torch.equal(actual[batch.special_mask], baseline[batch.special_mask])
    padding = wrapper.model.embedding.weight[wrapper.vocab.pad_id].detach()
    assert torch.equal(
        baseline[~batch.special_mask], padding.expand_as(baseline[~batch.special_mask])
    )
    old_lengths, old_mask = batch.lengths.clone(), batch.pooling_mask.clone()
    baseline.requires_grad_()
    score = wrapper.attribution_logits(baseline, batch)[:, 0].sum()
    gradient = torch.autograd.grad(score, baseline)[0]
    assert torch.isfinite(gradient).all()
    assert gradient[~batch.special_mask].abs().sum() > 0
    assert torch.equal(batch.lengths, old_lengths) and torch.equal(batch.pooling_mask, old_mask)


def test_empty_input_uses_synthetic_unk_without_a_fake_word():
    wrapper = wrapper_for()
    batch = wrapper.encode_for_attribution([""])
    assert batch.token_words == [[None]]
    assert batch.special_mask.tolist() == [[True]]
    assert batch.coverage == [{"total_tokens": 0, "retained_tokens": 0, "truncated": False}]
    actual, baseline = wrapper.attribution_embeddings(batch)
    assert torch.equal(actual, baseline)
    assert torch.isfinite(wrapper.attribution_logits(actual, batch)).all()


def test_embedding_forward_rejects_wrong_shapes_and_invalid_lengths():
    wrapper = wrapper_for()
    batch = wrapper.encode_for_attribution(["dobry film"])
    embedded, _ = wrapper.attribution_embeddings(batch)
    with pytest.raises(ValueError):
        wrapper.attribution_logits(embedded[:, :1], batch)
    batch.lengths[0] = 0
    with pytest.raises(ValueError):
        wrapper.attribution_logits(embedded, batch)


@pytest.mark.parametrize("dataset", ["sst2", "snli", "polemo2", "cdsc_e"])
def test_existing_local_checkpoint_prediction_is_preserved(dataset):
    path = Path("models/bilstm") / f"{dataset}.pt"
    if not path.exists():
        pytest.skip("Local checkpoint not present")
    wrapper = BiLSTMPredictProba.load(path)
    texts = (
        ["Żółć, film! 😀", ""]
        if dataset in {"sst2", "polemo2"}
        else [("Kot śpi.", "Kot biega."), ("", "")]
    )
    expected = wrapper.predict_proba(texts)
    batch = wrapper.encode_for_attribution(texts)
    actual, _ = wrapper.attribution_embeddings(batch)
    logits = wrapper.attribution_logits(actual.requires_grad_(), batch)
    np.testing.assert_allclose(logits.softmax(-1).detach().numpy(), expected, atol=1e-6)
    gradient = torch.autograd.grad(logits[0, 0], actual)[0]
    assert torch.isfinite(gradient).all()
    assert gradient[0].abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_cuda_eval_backward_without_enabling_dropout():
    wrapper = wrapper_for()
    wrapper.device = torch.device("cuda")
    wrapper.model.to(wrapper.device)
    batch = wrapper.encode_for_attribution(["dobry film"])
    actual, _ = wrapper.attribution_embeddings(batch)
    actual.requires_grad_()
    gradient = torch.autograd.grad(wrapper.attribution_logits(actual, batch).sum(), actual)[0]
    assert torch.isfinite(gradient).all()
    assert not wrapper.model.training
