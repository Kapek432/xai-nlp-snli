"""Separate recurrent paths, fixed attribution structure and checkpoint compatibility."""

import numpy as np
import pytest
import torch

from explain.ig import explain_ig
from neural.bilstm import BiLSTMClassifier, BiLSTMPredictProba
from tests.test_gradient_adapter import wrapper_for


def biencoder(dataset="snli", max_len=12):
    wrapper = wrapper_for(dataset, max_len=max_len)
    old = wrapper.model
    wrapper.model = BiLSTMClassifier(
        vocab_size=len(wrapper.vocab),
        embed_dim=6,
        hidden_size=4,
        num_layers=1,
        dropout=0,
        n_classes=3,
        pad_id=wrapper.vocab.pad_id,
        architecture="b",
        sep_id=wrapper.vocab.sep_id,
    )
    wrapper.model.embedding.load_state_dict(old.embedding.state_dict())
    wrapper.model.eval()
    return wrapper


def test_separate_encoders_and_exact_pair_composition():
    wrapper = biencoder()
    captured = []
    hook = wrapper.model.classifier.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().clone())
    )
    wrapper.predict_proba([("kot śpi", "pies biega"), ("p h", "pies biega")])
    hook.remove()
    representation = captured[0]
    u, v, difference, product = representation.chunk(4, dim=1)
    assert not torch.allclose(u[0], u[1])
    torch.testing.assert_close(v[0], v[1])  # Changing P cannot affect the H encoder.
    torch.testing.assert_close(difference, (u - v).abs())
    torch.testing.assert_close(product, u * v)
    ids = torch.tensor([wrapper.vocab.encode(["pies", "biega"])])
    with torch.no_grad():
        output, _ = wrapper.model.lstm(wrapper.model.embedding(ids))
    torch.testing.assert_close(v[0], output.mean(dim=1)[0])
    before = wrapper.predict_proba([("kot śpi", "pies biega")])
    with torch.no_grad():
        wrapper.model.embedding.weight[wrapper.vocab.sep_id].fill_(10000)
    np.testing.assert_allclose(wrapper.predict_proba([("kot śpi", "pies biega")]), before)


@pytest.mark.parametrize("dataset", ["snli", "cdsc_e"])
def test_gradients_spans_and_ig_backend_parity(dataset):
    wrapper = biencoder(dataset, max_len=5)
    text = ("kot kot żółć", "kot pies nieznane")
    batch = wrapper.encode_for_attribution([text])
    embedded, baseline = wrapper.attribution_embeddings(batch)
    logits = wrapper.attribution_logits(embedded.requires_grad_(), batch)
    np.testing.assert_allclose(
        logits.softmax(-1).detach(), wrapper.predict_proba([text]), atol=1e-7
    )
    grad = torch.autograd.grad(logits[0, 0], embedded)[0]
    segments = batch.model_inputs["segment_ids"]
    for segment in (0, 1):
        assert grad[segments == segment].abs().sum() > 0
    assert torch.count_nonzero(grad[batch.special_mask]) == 0
    assert torch.equal(embedded[batch.special_mask], baseline[batch.special_mask])
    assert {word.segment for word in batch.token_words[0] if word} == {"premise", "hypothesis"}
    assert batch.coverage[0]["truncated"]
    explanations = [
        explain_ig(wrapper, [text], backend=backend, n_steps=16, task=dataset)[0]
        for backend in ("own", "captum")
    ]
    np.testing.assert_allclose(
        explanations[0].importances(), explanations[1].importances(), atol=1e-6
    )


@pytest.mark.parametrize("texts", [[("", ""), ("p", "")], [("", "h"), ("p p", "h")]])
def test_empty_segments_and_batch_padding(texts):
    wrapper = biencoder()
    probabilities = wrapper.predict_proba(texts)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-7)
    np.testing.assert_allclose(
        probabilities, np.concatenate([wrapper.predict_proba([x]) for x in texts]), atol=1e-7
    )


def test_checkpoint_roundtrip_and_actual_legacy_config(tmp_path):
    wrapper = biencoder()
    path = tmp_path / "b.pt"
    wrapper.save(path)
    loaded = BiLSTMPredictProba.load(path)
    assert loaded.model.architecture == "b"
    np.testing.assert_array_equal(
        wrapper.predict_proba([("p", "h")]), loaded.predict_proba([("p", "h")])
    )
    legacy = wrapper_for("snli")
    legacy.save(path)
    payload = torch.load(path, weights_only=False)
    payload["model_config"].pop("architecture")
    payload["model_config"].pop("sep_id")
    torch.save(payload, path)
    restored = BiLSTMPredictProba.load(path)
    assert restored.model.architecture == "a"
    np.testing.assert_array_equal(
        legacy.predict_proba([("p", "h")]), restored.predict_proba([("p", "h")])
    )


def test_invalid_architecture_and_missing_fixed_structure():
    wrapper = biencoder()
    batch = wrapper.encode_for_attribution([("p", "h")])
    embedded, _ = wrapper.attribution_embeddings(batch)
    with pytest.raises(ValueError, match="original segment"):
        wrapper.model.forward_from_embeddings(embedded, batch.lengths, batch.pooling_mask)
    with pytest.raises(ValueError, match="exactly one SEP"):
        wrapper.model(torch.tensor([[wrapper.vocab.stoi["p"]]]), torch.tensor([1]))
    wrapper.mode = "sst2"
    wrapper.dataset_id = "sst2"
    with pytest.raises(ValueError, match="only valid for pair"):
        wrapper.__post_init__()


def test_minimum_budget_does_not_invent_content():
    wrapper = biencoder(max_len=1)
    batch = wrapper.encode_for_attribution([("p", "h")])
    assert batch.model_inputs["segment_ids"].tolist() == [[-1]]
    assert batch.token_words == [[None]]
    embedded, _ = wrapper.attribution_embeddings(batch)
    logits = wrapper.attribution_logits(embedded.requires_grad_(), batch)
    grad = torch.autograd.grad(logits.sum(), embedded)[0]
    assert torch.count_nonzero(grad) == 0
    assert torch.isfinite(logits).all()
