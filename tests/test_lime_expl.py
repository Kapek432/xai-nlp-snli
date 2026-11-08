"""Occurrence-level LIME uses the native probability model and a verifiable local Ridge."""

import math
import random

import numpy as np
import pytest

from explain.lime_expl import explain_lime
from tests.test_gradient_adapter import wrapper_for
from tests.test_perturbation_explainers import CountModel
from tests.test_transformer import tiny_wrapper


def test_additive_probability_model_is_recovered_without_regularization():
    result = explain_lime(
        CountModel(), ["good bad"], target=1, seed=101, num_samples=128, ridge_alpha=0
    )[0]
    assert result.predicted_label == 0 and result.metadata["target_index"] == 1
    np.testing.assert_allclose(result.importances(), [0.15, -0.2], atol=1e-8)
    assert result.metadata["intercept"] == pytest.approx(0.5)
    assert result.metadata["local_prediction"] == pytest.approx(0.45)
    assert result.metadata["fit_r2"] == pytest.approx(1.0)


def test_default_weighted_ridge_matches_known_one_feature_solution():
    samples, alpha = 32, 1.0
    result = explain_lime(CountModel(), ["good"], num_samples=samples, ridge_alpha=alpha)[0]
    absent_weight = (samples - 1) * math.exp(-8)  # distance=100, kernel_width=25
    centered_sum_squares = absent_weight / (1 + absent_weight)
    expected = 0.15 * centered_sum_squares / (centered_sum_squares + alpha)
    assert result.importances()[0] == pytest.approx(expected, abs=1e-10)
    assert result.metadata["feature_selection"] == "none"
    assert result.metadata["unique_model_queries"] == 2


def test_repeated_words_and_nli_segments_are_separate_features():
    result = explain_lime(
        CountModel(),
        [("good bad", "good")],
        target=1,
        seed=102,
        num_samples=256,
        ridge_alpha=0,
        task="snli",
    )[0]
    np.testing.assert_allclose(result.importances(), [0.15, -0.2, 0.15], atol=1e-8)
    assert [(a.segment, a.start, a.end) for a in result.attributions] == [
        ("premise", 0, 4),
        ("premise", 5, 8),
        ("hypothesis", 0, 4),
    ]
    assert result.predicted_label == 1


def test_seed_is_local_and_results_do_not_depend_on_batch_order_or_predict_batch():
    random.seed(8)
    np.random.seed(9)
    before_random, before_numpy = random.getstate(), np.random.get_state()
    texts = ["good bad good", "bad good"]
    first = explain_lime(CountModel(), texts, seed=101, num_samples=32, batch_size=2)
    reverse = explain_lime(CountModel(), texts[::-1], seed=101, num_samples=32, batch_size=7)
    for a, b in zip(first, reverse[::-1], strict=True):
        np.testing.assert_allclose(a.importances(), b.importances(), atol=1e-12)
        assert a.metadata["neighborhood_sha256"] == b.metadata["neighborhood_sha256"]
    other = explain_lime(CountModel(), texts[:1], seed=102, num_samples=32)[0]
    assert first[0].metadata["neighborhood_sha256"] != other.metadata["neighborhood_sha256"]
    assert random.getstate() == before_random
    after_numpy = np.random.get_state()
    np.testing.assert_array_equal(before_numpy[1], after_numpy[1])
    assert before_numpy[2:] == after_numpy[2:]


def test_mask_and_bounded_calls_keep_original_target_and_signed_coefficients():
    model = CountModel()
    result = explain_lime(
        model,
        ["good bad good"],
        seed=101,
        num_samples=64,
        ridge_alpha=0,
        mode="mask",
        mask_token="[MASK]",
        batch_size=2,
    )[0]
    np.testing.assert_allclose(result.importances(), [0.15, -0.2, 0.15], atol=1e-8)
    assert all(len(batch) <= 2 for batch in model.calls)
    assert result.metadata["target_index"] == 1
    assert result.metadata["mode"] == "mask"


def test_empty_batch_and_no_words_skip_regression():
    assert explain_lime(CountModel(), []) == []
    result = explain_lime(CountModel(), [""])[0]
    assert result.attributions == [] and result.metadata["fit_skipped"] == "no_visible_words"
    assert result.metadata["local_prediction"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "options",
    [
        {"num_samples": 1},
        {"num_samples": True},
        {"seed": -1},
        {"target": True},
        {"target": 9},
        {"kernel_width": 0},
        {"kernel_width": float("nan")},
        {"ridge_alpha": -1},
        {"batch_size": 0},
        {"mode": "pad"},
        {"mode": "mask"},
    ],
)
def test_invalid_lime_protocol_is_rejected(options):
    with pytest.raises(ValueError):
        explain_lime(CountModel(), ["good"], **options)


@pytest.mark.parametrize("family", ["bilstm", "transformer"])
@pytest.mark.parametrize("dataset", ["sst2", "snli", "polemo2", "cdsc_e"])
def test_real_adapters_keep_visible_offsets_and_support_faithfulness(family, dataset):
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
    before = model.predict_proba([item])
    result = explain_lime(model, [item], task=dataset, seed=101, num_samples=16)[0]
    reference = explain_occlusion(model, [item], task=dataset)[0]
    assert [(a.word, a.start, a.end, a.segment) for a in result.attributions] == [
        (a.word, a.start, a.end, a.segment) for a in reference.attributions
    ]
    assert result.metadata["input_coverage"]["truncated"] is True
    assert np.isfinite(result.importances()).all()
    evaluate_faithfulness(model, [item], [result], k_percents=[0, 50, 100])
    np.testing.assert_allclose(before, model.predict_proba([item]), atol=1e-7)


def test_structural_markers_survive_and_hidden_suffix_never_enters_neighborhood():
    model = tiny_wrapper(max_len=4)
    original, calls = model.predict_proba, []

    def recorded(texts):
        calls.extend(texts)
        return original(texts)

    model.predict_proba = recorded
    result = explain_lime(model, ["good [MASK] film hidden"], num_samples=16)[0]
    assert result.words() == ["good"]
    assert calls[0] == "good [MASK] film hidden"
    assert all(
        "[MASK]" in text and "hidden" not in text and "film" not in text for text in calls[1:]
    )


def test_native_mask_and_tiny_kernel_are_handled_explicitly():
    model = tiny_wrapper()
    result = explain_lime(model, ["good film"], mode="mask", num_samples=16)[0]
    assert result.metadata["mask_token"] == model.tokenizer.mask_token
    with pytest.raises(ValueError, match="kernel|weight"):
        explain_lime(CountModel(), ["good bad"], num_samples=16, kernel_width=1e-12)
