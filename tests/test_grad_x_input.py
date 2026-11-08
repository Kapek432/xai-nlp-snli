"""Analytic gradient-times-embedding scores and parity with shared neural adapters."""

import numpy as np
import pytest
import torch

from explain.grad_x_input import explain_grad_x_input
from explain.ig import explain_ig
from tests.test_gradient_adapter import wrapper_for
from tests.test_ig import AnalyticalModel
from tests.test_transformer import tiny_wrapper


def test_linear_and_nonlinear_formula_is_not_integrated_gradients():
    linear = explain_grad_x_input(AnalyticalModel(), ["2 3"])[0]
    np.testing.assert_allclose(linear.importances(), [4, 6])
    nonlinear = explain_grad_x_input(AnalyticalModel(power=4), ["1 2"])[0]
    np.testing.assert_allclose(nonlinear.importances(), [8, 128])
    assert nonlinear.method == "grad_x_input"
    assert nonlinear.metadata["score"] == "logit"
    assert "convergence_delta" not in nonlinear.metadata


def test_probability_gradient_and_explicit_target_under_no_grad():
    model = AnalyticalModel()
    with torch.no_grad():
        result = explain_grad_x_input(model, ["1 2"], target=1, score="probability")[0]
    p = model.predict_proba(["1 2"])[0, 1]
    np.testing.assert_allclose(
        result.importances(), -3 * p * (1 - p) * np.array([1, 2]), atol=1e-12
    )
    assert result.predicted_label == 0 and result.metadata["target_index"] == 1


@pytest.mark.parametrize(
    "options",
    [{"target": True}, {"target": -1}, {"target": 2}, {"score": "bad"}, {"aggregation": "bad"}],
)
def test_invalid_parameters_fail(options):
    with pytest.raises(ValueError):
        explain_grad_x_input(AnalyticalModel(), ["1 2"], **options)


def test_gradient_adapter_is_required_and_empty_batch_is_valid():
    with pytest.raises(TypeError, match="gradient"):
        explain_grad_x_input(object(), ["text"])
    assert explain_grad_x_input(AnalyticalModel(), []) == []


@pytest.mark.parametrize("dataset", ["sst2", "snli", "polemo2", "cdsc_e"])
@pytest.mark.parametrize("family", ["bilstm", "transformer"])
def test_native_adapters_match_ig_words_without_changing_parameter_gradients(dataset, family):
    from eval.faithfulness import evaluate_faithfulness

    model = (
        wrapper_for(dataset, max_len=5) if family == "bilstm" else tiny_wrapper(dataset, max_len=6)
    )
    for parameter in model.model.parameters():
        parameter.grad = torch.full_like(parameter, 0.25)
    before_grad = [p.grad.clone() for p in model.model.parameters()]
    item = (
        "good film Żółć film hidden suffix"
        if dataset in {"sst2", "polemo2"}
        else ("kot śpi p p p", "pies biega h h h")
    )
    before = model.predict_proba([item])
    result = explain_grad_x_input(model, [item], task=dataset)[0]
    ig = explain_ig(model, [item], backend="own", n_steps=2, task=dataset)[0]
    assert [(a.word, a.start, a.end, a.segment) for a in result.attributions] == [
        (a.word, a.start, a.end, a.segment) for a in ig.attributions
    ]
    assert result.metadata["input_coverage"]["truncated"] is True
    assert np.isfinite(result.importances()).all()
    assert all(
        torch.equal(p.grad, old)
        for p, old in zip(model.model.parameters(), before_grad, strict=True)
    )
    evaluate_faithfulness(model, [item], [result], k_percents=[0, 50, 100])
    np.testing.assert_allclose(before, model.predict_proba([item]), atol=1e-7)


def test_empty_input_and_structural_markers_are_not_attributed():
    assert explain_grad_x_input(wrapper_for(), [""])[0].attributions == []
    model = tiny_wrapper()
    result = explain_grad_x_input(model, ["good film [MASK]"])[0]
    assert result.words() == ["good", "film"]
