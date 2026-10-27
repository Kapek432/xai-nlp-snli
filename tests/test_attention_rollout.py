"""Rollout references pin residual normalization, layer order and source projection."""

import numpy as np
import pytest
import torch

from explain.attention import explain_attention_rollout
from tests.test_gradient_adapter import wrapper_for
from tests.test_transformer import tiny_wrapper


def test_two_noncommuting_layers_head_mean_and_residual_match_hand_result():
    model = tiny_wrapper()
    first = torch.eye(4).repeat(1, 2, 1, 1)
    first[0, 0, 0] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    first[0, 1, 0] = torch.tensor([0.0, 0.6, 0.4, 0.0])
    second = torch.eye(4).repeat(1, 2, 1, 1)
    second[:, :, 0] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    second[:, :, 2] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    model.get_attentions = lambda texts: (first, second)
    result = explain_attention_rollout(model, ["good film"])[0]
    np.testing.assert_allclose(result.importances(), [0.2, 0.55], atol=1e-7)
    assert result.metadata["structural_mass"] == pytest.approx(0.25)
    assert result.metadata["content_mass"] == pytest.approx(0.75)
    assert result.metadata["class_dependent"] is False
    assert result.metadata["num_layers"] == 2


@pytest.mark.parametrize("dataset", ["sst2", "snli", "polemo2", "cdsc_e"])
def test_real_native_attention_offsets_and_comp_suff(dataset):
    from eval.faithfulness import evaluate_faithfulness
    from explain.occlusion import explain_occlusion

    model = tiny_wrapper(dataset, max_len=6)
    item = (
        "goodfilm Żółć good hidden"
        if dataset in {"sst2", "polemo2"}
        else ("kot śpi p p p", "pies biega h h h")
    )
    before = model.predict_proba([item])
    result = explain_attention_rollout(model, [item], task=dataset)[0]
    reference = explain_occlusion(model, [item])[0]
    assert [(a.word, a.segment, a.start, a.end) for a in result.attributions] == [
        (a.word, a.segment, a.start, a.end) for a in reference.attributions
    ]
    assert result.metadata["input_coverage"]["truncated"]
    assert np.isfinite(result.importances()).all()
    assert all(v >= 0 for v in result.importances())
    assert sum(result.importances()) == pytest.approx(result.metadata["content_mass"])
    evaluate_faithfulness(model, [item], [result], k_percents=[0, 50, 100])
    np.testing.assert_allclose(before, model.predict_proba([item]), atol=1e-7)
    assert all(p.grad is None for p in model.model.parameters())


def test_class_target_changes_metrics_target_but_never_attention_scores():
    model = tiny_wrapper()
    first = explain_attention_rollout(model, ["good film"], target=0)[0]
    second = explain_attention_rollout(model, ["good film"], target=1)[0]
    np.testing.assert_array_equal(first.importances(), second.importances())
    assert first.metadata["target_index"] == 0 and second.metadata["target_index"] == 1


def test_subword_aggregation_sum_mean_max_is_explicit():
    model = tiny_wrapper()
    summed = explain_attention_rollout(model, ["goodfilm"], aggregation="sum")[0]
    mean = explain_attention_rollout(model, ["goodfilm"], aggregation="mean")[0]
    maximum = explain_attention_rollout(model, ["goodfilm"], aggregation="max")[0]
    assert summed.words() == ["goodfilm"]
    assert summed.importances()[0] == pytest.approx(2 * mean.importances()[0])
    assert mean.importances()[0] <= maximum.importances()[0] <= summed.importances()[0]


def test_empty_input_is_finite_and_batch_order_independent():
    model = tiny_wrapper()
    assert explain_attention_rollout(model, []) == []
    result = explain_attention_rollout(model, [""])[0]
    assert result.attributions == [] and result.metadata["content_mass"] == 0
    assert result.metadata["structural_mass"] == pytest.approx(1.0)
    results = explain_attention_rollout(model, ["good", "good film"])
    other = explain_attention_rollout(model, ["good film", "good"])
    for x, y in zip(results, other[::-1], strict=True):
        np.testing.assert_array_equal(x.importances(), y.importances())


def test_padding_does_not_contribute_to_rollout():
    from explain.attention import rollout_matrix

    attention = torch.tensor([[[[0.2, 0.8, 0.0], [0.3, 0.7, 0.0], [0.9, 0.1, 0.0]]]])
    matrix = rollout_matrix((attention,), torch.tensor([[True, True, False]]))
    np.testing.assert_allclose(
        matrix[0].numpy(), [[0.6, 0.4, 0.0], [0.15, 0.85, 0.0], [0.0, 0.0, 0.0]]
    )


@pytest.mark.parametrize("kind", ["empty", "shape", "nan", "negative", "zeros"])
def test_malformed_backend_attention_is_rejected(kind):
    model = tiny_wrapper()
    a = torch.ones(1, 2, 4, 4) / 4
    if kind == "empty":
        layers = ()
    elif kind == "shape":
        layers = (a[:, :, :3],)
    else:
        a[0, 0, 0, 0] = {"nan": float("nan"), "negative": -1.0, "zeros": 0.0}.get(kind, 0.0)
        if kind == "zeros":
            a.zero_()
        layers = (a,)
    model.get_attentions = lambda texts: layers
    with pytest.raises((ValueError, RuntimeError), match="attention|Attention"):
        explain_attention_rollout(model, ["good film"])


def test_unsupported_models_invalid_settings_and_missing_cls_are_rejected():
    with pytest.raises(TypeError, match="attention|transformer"):
        explain_attention_rollout(wrapper_for("sst2"), ["good"])
    model = tiny_wrapper()
    for options in ({"target": 9}, {"target": True}, {"aggregation": "median"}):
        with pytest.raises(ValueError):
            explain_attention_rollout(model, ["good"], **options)
    model.tokenizer.cls_token_id = model.tokenizer.unk_token_id
    with pytest.raises(ValueError, match="CLS"):
        explain_attention_rollout(model, ["good"])
