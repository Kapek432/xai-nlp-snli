"""Analytical, numerical and checkpoint controls for Integrated Gradients."""

import numpy as np
import pytest
import torch

from common.perturbations import input_words
from common.words import WordSpan
from explain.ig import explain_ig
from neural.attribution import AttributionBatch


class AnalyticalModel:
    """A linear or quartic embedding model with known integrated attributions."""

    def __init__(self, power=1):
        self.power = power

    def encode_for_attribution(self, texts):
        text = texts[0]
        words = input_words(text)
        ids = torch.tensor([[int(w.text) for w in words]])
        mask = torch.ones_like(ids, dtype=torch.bool)
        return AttributionBatch(
            ids,
            torch.tensor([len(words)]),
            mask,
            mask,
            ~mask,
            [words],
            [{"total_tokens": len(words), "retained_tokens": len(words), "truncated": False}],
        )

    def attribution_embeddings(self, batch):
        actual = batch.input_ids.to(torch.float64).unsqueeze(-1)
        return actual, torch.zeros_like(actual)

    def attribution_logits(self, embedded, batch):
        total = embedded.pow(self.power).sum(dim=(1, 2))
        return torch.stack([2 * total + 1, -total + 1], dim=1)

    def predict_proba(self, texts):
        batch = self.encode_for_attribution(texts)
        actual, _ = self.attribution_embeddings(batch)
        return self.attribution_logits(actual, batch).softmax(-1).numpy()


@pytest.mark.parametrize("backend", ["own", "captum"])
def test_linear_attributions_and_completeness_are_exact(backend):
    result = explain_ig(AnalyticalModel(), ["2 3"], backend=backend, n_steps=16)[0]
    np.testing.assert_allclose(result.importances(), [4, 6], atol=1e-12)
    assert result.predicted_label == 0
    assert result.metadata["target_index"] == 0
    assert abs(result.metadata["convergence_delta"]) < 1e-12
    assert result.metadata["output_delta"] == 10
    assert result.metadata["integration_method"] == "riemann_middle"


@pytest.mark.parametrize("backend", ["own", "captum"])
def test_explicit_target_preserves_original_prediction(backend):
    result = explain_ig(AnalyticalModel(), ["2 3"], backend=backend, target=1, n_steps=8)[0]
    np.testing.assert_allclose(result.importances(), [-2, -3], atol=1e-12)
    assert result.predicted_label == 0
    assert result.metadata["target_index"] == 1


def test_midpoint_completeness_error_decreases_and_matches_captum():
    model = AnalyticalModel(power=4)
    coarse = explain_ig(model, ["1 2"], backend="own", n_steps=1)[0]
    fine = explain_ig(model, ["1 2"], backend="own", n_steps=64)[0]
    captum = explain_ig(model, ["1 2"], backend="captum", n_steps=64)[0]
    assert abs(fine.metadata["convergence_delta"]) < abs(coarse.metadata["convergence_delta"])
    np.testing.assert_allclose(fine.importances(), captum.importances(), atol=1e-12)


def test_gauss_quadrature_integrates_quartic_model_with_three_nodes():
    result = explain_ig(
        AnalyticalModel(power=4),
        ["1 2"],
        backend="captum",
        n_steps=3,
        integration_method="gausslegendre",
    )[0]
    np.testing.assert_allclose(result.importances(), [2, 32], rtol=1e-6)
    assert abs(result.metadata["convergence_delta"]) < 1e-5
    assert result.metadata["integration_method"] == "gausslegendre"


def test_own_backend_rejects_unimplemented_quadrature():
    with pytest.raises(ValueError, match="integration"):
        explain_ig(AnalyticalModel(), ["1"], backend="own", integration_method="gausslegendre")


@pytest.mark.parametrize("backend", ["own", "captum"])
def test_probability_scale_and_no_grad_caller_are_supported(backend):
    model = AnalyticalModel()
    with torch.no_grad():
        result = explain_ig(model, ["1 2"], backend=backend, n_steps=128, score="probability")[0]
    assert result.metadata["score"] == "probability"
    assert abs(result.metadata["convergence_delta"]) < 1e-4
    assert result.metadata["output_delta"] <= 1


@pytest.mark.parametrize(
    "options",
    [
        {"n_steps": 0},
        {"n_steps": -1},
        {"n_steps": True},
        {"n_steps": 1.5},
        {"backend": "unknown"},
        {"score": "unknown"},
        {"target": 2},
        {"target": -1},
        {"target": True},
        {"aggregation": "unknown"},
    ],
)
def test_invalid_options_are_rejected(options):
    with pytest.raises(ValueError):
        explain_ig(AnalyticalModel(), ["1 2"], **options)


def test_gradient_capability_is_required_and_empty_batch_is_valid():
    with pytest.raises(TypeError, match="gradient"):
        explain_ig(object(), ["text"])
    assert explain_ig(AnalyticalModel(), []) == []


def test_bilstm_explanation_has_original_spans_and_truncation():
    from tests.test_gradient_adapter import wrapper_for

    wrapper = wrapper_for(max_len=2)
    own = explain_ig(wrapper, ["Żółć film niewidziany"], backend="own", n_steps=16)[0]
    captum = explain_ig(wrapper, ["Żółć film niewidziany"], backend="captum", n_steps=16)[0]
    assert own.words() == ["Żółć", "film"]
    assert [(a.start, a.end) for a in own.attributions] == [(0, 4), (5, 9)]
    assert own.metadata["input_coverage"]["truncated"] is True
    np.testing.assert_allclose(own.importances(), captum.importances(), atol=1e-7)


def test_empty_bilstm_input_has_zero_attributions_and_zero_delta():
    from tests.test_gradient_adapter import wrapper_for

    result = explain_ig(wrapper_for(), [""], backend="own", n_steps=4)[0]
    assert result.attributions == []
    assert result.metadata["output_delta"] == 0
    assert result.metadata["convergence_delta"] == 0


def test_default_target_is_chosen_independently_for_each_example():
    results = explain_ig(AnalyticalModel(), ["1 2", "-1 -2"], backend="own", n_steps=4)
    assert [r.predicted_label for r in results] == [0, 1]
    assert [r.metadata["target_index"] for r in results] == [0, 1]


@pytest.mark.parametrize("backend", ["own", "captum"])
@pytest.mark.parametrize("aggregation, expected", [("mean", 3), ("max", 4)])
def test_completeness_is_measured_before_subword_aggregation(backend, aggregation, expected):
    class SplitWordModel(AnalyticalModel):
        def encode_for_attribution(self, texts):
            ids = torch.tensor([[1, 2]])
            mask = torch.ones_like(ids, dtype=torch.bool)
            return AttributionBatch(
                ids,
                torch.tensor([2]),
                mask,
                mask,
                ~mask,
                [[WordSpan("1", 0, 1), WordSpan("2", 1, 2)]],
                [{"total_tokens": 2, "retained_tokens": 2, "truncated": False}],
            )

    result = explain_ig(
        SplitWordModel(), ["12"], backend=backend, n_steps=8, aggregation=aggregation
    )[0]
    assert result.words() == ["12"]
    assert result.importances() == [expected]
    assert result.metadata["attribution_sum"] == 6
    assert result.metadata["convergence_delta"] == 0


def test_signed_max_keeps_coordinate_sign_without_changing_completeness():
    class TwoCoordinates(AnalyticalModel):
        def attribution_embeddings(self, batch):
            actual, _ = super().attribution_embeddings(batch)
            actual = torch.cat((actual, -2 * actual), dim=-1)
            return actual, torch.zeros_like(actual)

    options = dict(target=0, n_steps=8)
    default = explain_ig(TwoCoordinates(), ["2 3"], **options)[0]
    reduced = explain_ig(
        TwoCoordinates(),
        ["2 3"],
        **options,
        embedding_reduction="signed_max",
        integration_batch_size=4,
    )[0]
    np.testing.assert_allclose(default.importances(), [-4, -6], atol=1e-12)
    np.testing.assert_allclose(reduced.importances(), [-8, -12], atol=1e-12)
    assert reduced.metadata["attribution_sum"] == default.metadata["attribution_sum"]
    assert reduced.metadata["convergence_delta"] == 0


@pytest.mark.parametrize("backend", ["own", "captum"])
def test_target_stays_fixed_when_winning_class_changes_along_path(backend):
    class SwitchingModel(AnalyticalModel):
        def attribution_logits(self, embedded, batch):
            total = embedded.sum(dim=(1, 2))
            return torch.stack([2 * total - 3, 0 * total + 2], dim=1)

    result = explain_ig(SwitchingModel(), ["1 2"], backend=backend, n_steps=16)[0]
    assert result.predicted_label == 0
    np.testing.assert_allclose(result.importances(), [2, 4], atol=1e-12)
    assert result.metadata["output_delta"] == 6
    assert result.metadata["convergence_delta"] == 0
