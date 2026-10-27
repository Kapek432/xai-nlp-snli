"""SHAP on a native occurrence game, including exact low-order reference functions."""

import random

import numpy as np
import pytest

from explain.shap_expl import explain_shap
from tests.test_gradient_adapter import wrapper_for
from tests.test_perturbation_explainers import CountModel
from tests.test_transformer import tiny_wrapper


def test_additive_values_are_signed_with_fixed_nonpredicted_target():
    result = explain_shap(CountModel(), ["good bad"], target=1, max_evals=5)[0]
    np.testing.assert_allclose(result.importances(), [0.15, -0.2], atol=1e-10)
    assert result.predicted_label == 0
    assert result.metadata["target_index"] == 1
    assert result.metadata["base_value"] == pytest.approx(0.5)
    assert result.metadata["additivity_residual"] == pytest.approx(0, abs=1e-10)
    assert result.metadata["permutation_cycles"] == 1


class InteractionModel:
    def predict_proba(self, texts):
        p = np.array([0.2 + 0.4 * ("good" in t and "film" in t) for t in texts])
        return np.column_stack([1 - p, p])


def test_two_feature_interaction_shares_value_symmetrically():
    result = explain_shap(InteractionModel(), ["good film"], target=1, max_evals=5)[0]
    np.testing.assert_allclose(result.importances(), [0.2, 0.2], atol=1e-10)
    assert result.metadata["base_value"] == pytest.approx(0.2)
    assert result.metadata["original_target_probability"] == pytest.approx(0.6)


def test_repeated_occurrences_and_pair_offsets_do_not_merge():
    result = explain_shap(CountModel(), [("good bad", "good")], target=1, max_evals=7)[0]
    np.testing.assert_allclose(result.importances(), [0.15, -0.2, 0.15], atol=1e-10)
    assert [(a.segment, a.start, a.end) for a in result.attributions] == [
        ("premise", 0, 4),
        ("premise", 5, 8),
        ("hypothesis", 0, 4),
    ]


def test_minimum_budget_is_not_silently_increased():
    with pytest.raises(ValueError, match="7"):
        explain_shap(CountModel(), ["good bad good"], max_evals=6)


def test_empty_inputs_skip_library_with_finite_base():
    assert explain_shap(CountModel(), []) == []
    result = explain_shap(CountModel(), [""])[0]
    assert result.attributions == []
    assert result.metadata["base_value"] == pytest.approx(0.5)
    assert result.metadata["permutation_cycles"] == 0


def test_rng_is_restored_and_order_batch_size_do_not_change_values():
    random.seed(8)
    np.random.seed(9)
    before, python_before = np.random.get_state(), random.getstate()
    texts = ["good film bad", "bad good"]
    a = explain_shap(CountModel(), texts, seed=101, batch_size=2, max_evals=28)
    b = explain_shap(CountModel(), texts[::-1], seed=101, batch_size=7, max_evals=28)
    for x, y in zip(a, b[::-1], strict=True):
        np.testing.assert_allclose(x.importances(), y.importances(), atol=1e-12)
        assert x.metadata["derived_seed"] == y.metadata["derived_seed"]
    np.testing.assert_array_equal(before[1], np.random.get_state()[1])
    assert before[2:] == np.random.get_state()[2:]
    assert python_before == random.getstate()


def test_mask_mode_queries_are_bounded_and_deduplicated():
    model = CountModel()
    result = explain_shap(
        model,
        ["good bad good"],
        target=1,
        mode="mask",
        mask_token="[MASK]",
        batch_size=2,
        max_evals=28,
    )[0]
    np.testing.assert_allclose(result.importances(), [0.15, -0.2, 0.15], atol=1e-10)
    assert all(len(batch) <= 2 for batch in model.calls)
    calls = [t for batch in model.calls for t in batch]
    assert len(calls) == len(set(calls)) == result.metadata["unique_model_queries"]


@pytest.mark.parametrize(
    "options",
    [
        {"max_evals": 0},
        {"max_evals": True},
        {"seed": -1},
        {"seed": True},
        {"target": True},
        {"target": 9},
        {"batch_size": 0},
        {"mode": "pad"},
        {"mode": "mask"},
    ],
)
def test_invalid_settings_are_rejected(options):
    with pytest.raises(ValueError):
        explain_shap(CountModel(), ["good"], **options)


@pytest.mark.parametrize("family", ["bilstm", "transformer"])
@pytest.mark.parametrize("dataset", ["sst2", "snli", "polemo2", "cdsc_e"])
def test_real_adapters_match_visible_offsets_and_faithfulness(family, dataset):
    from eval.faithfulness import evaluate_faithfulness
    from explain.occlusion import explain_occlusion

    model = (
        wrapper_for(dataset, max_len=5) if family == "bilstm" else tiny_wrapper(dataset, max_len=6)
    )
    item = (
        "good film Żółć film hidden suffix"
        if dataset in {"sst2", "polemo2"}
        else ("kot śpi p p p", "pies biega h h h")
    )
    result = explain_shap(model, [item], task=dataset, max_evals=32)[0]
    reference = explain_occlusion(model, [item])[0]
    assert [(a.word, a.segment, a.start, a.end) for a in result.attributions] == [
        (a.word, a.segment, a.start, a.end) for a in reference.attributions
    ]
    assert result.metadata["input_coverage"]["truncated"]
    assert abs(result.metadata["additivity_residual"]) < 1e-6
    evaluate_faithfulness(model, [item], [result], k_percents=[0, 50, 100])


def test_structural_markers_remain_and_suffix_is_never_revealed():
    model = tiny_wrapper(max_len=4)
    original, calls = model.predict_proba, []

    def recorded(texts):
        calls.extend(texts)
        return original(texts)

    model.predict_proba = recorded
    result = explain_shap(model, ["good [MASK] film hidden"], max_evals=6)[0]
    assert result.words() == ["good"]
    assert all("[MASK]" in t and "hidden" not in t and "film" not in t for t in calls[1:])


def test_numpy_rng_restored_on_model_error():
    class Broken(CountModel):
        def predict_proba(self, texts):
            if any(t == "" for t in texts):
                raise RuntimeError("failed prediction")
            return super().predict_proba(texts)

    np.random.seed(12)
    before = np.random.get_state()
    with pytest.raises(RuntimeError, match="failed prediction"):
        explain_shap(Broken(), ["good"])
    np.testing.assert_array_equal(before[1], np.random.get_state()[1])
    assert before[2:] == np.random.get_state()[2:]


class ThreeWayInteraction:
    def predict_proba(self, texts):
        p = np.array(
            [0.2 + 0.6 * all(w in t.split() for w in ["good", "film", "bad"]) for t in texts]
        )
        return np.column_stack([1 - p, p])


def test_three_way_interaction_samples_permutations_with_input_local_seed():
    model = ThreeWayInteraction()
    texts = ["good film bad", "bad film good"]
    forward = explain_shap(model, texts, target=1, max_evals=7, seed=101, batch_size=2)
    backward = explain_shap(model, texts[::-1], target=1, max_evals=7, seed=101, batch_size=5)
    for a, b in zip(forward, backward[::-1], strict=True):
        np.testing.assert_array_equal(a.importances(), b.importances())
        # One antithetic cycle attributes the three-way interaction to the
        # first and last permuted feature, unlike exact Shapley thirds.
        np.testing.assert_allclose(sorted(a.importances()), [0.0, 0.3, 0.3], atol=1e-12)
        assert abs(a.metadata["additivity_residual"]) < 1e-12
    variants = [
        explain_shap(model, texts[:1], target=1, max_evals=7, seed=seed)[0]
        for seed in [101, 102, 103]
    ]
    assert len({tuple(v.importances()) for v in variants}) > 1
    baseline = variants[0]
    again = explain_shap(model, texts[:1], target=1, max_evals=7, seed=101)[0]
    np.testing.assert_array_equal(baseline.importances(), again.importances())
