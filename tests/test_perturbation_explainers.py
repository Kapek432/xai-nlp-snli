"""Analytic perturbation scores, fixed targets and visible source occurrences."""

import random

import numpy as np
import pytest

from explain.occlusion import explain_occlusion
from explain.random_baseline import explain_random
from tests.test_gradient_adapter import wrapper_for
from tests.test_transformer import tiny_wrapper


class CountModel:
    def __init__(self):
        self.calls = []

    def predict_proba(self, texts):
        self.calls.append(texts)
        values = []
        for item in texts:
            text = item if isinstance(item, str) else " ".join(item)
            p = 0.5 + 0.15 * text.split().count("good") - 0.2 * text.split().count("bad")
            values.append([1 - p, p])
        return np.array(values)


def test_occlusion_known_scores_keep_target_when_prediction_flips():
    model = CountModel()
    result = explain_occlusion(model, ["good bad good"], batch_size=2)[0]
    assert result.predicted_label == 1 and result.metadata["target_index"] == 1
    np.testing.assert_allclose(result.importances(), [0.15, -0.2, 0.15], atol=1e-12)
    assert [(a.start, a.end) for a in result.attributions] == [(0, 4), (5, 8), (9, 13)]
    assert all(len(batch) <= 2 for batch in model.calls)
    explicit = explain_occlusion(model, ["good bad good"], target=0)[0]
    assert explicit.predicted_label == 1
    np.testing.assert_allclose(explicit.importances(), [-0.15, 0.2, -0.15], atol=1e-12)


def test_occlusion_nli_and_explicit_mask_keep_occurrences_separate():
    model = CountModel()
    result = explain_occlusion(model, [("good bad", "good")], mode="mask", mask_token="[MASK]")[0]
    assert [a.segment for a in result.attributions] == ["premise", "premise", "hypothesis"]
    assert model.calls[1] == [
        ("[MASK] bad", "good"),
        ("good [MASK]", "good"),
        ("good bad", "[MASK]"),
    ]
    np.testing.assert_allclose(result.importances(), [0.15, -0.2, 0.15])


def test_random_is_stable_under_reordering_batching_and_does_not_change_rng():
    model = CountModel()
    random.seed(19)
    np.random.seed(21)
    before_python, before_numpy = random.getstate(), np.random.get_state()
    first = explain_random(["good bad", "bad good"], model=model, seed=101)
    reverse = explain_random(["bad good", "good bad"], model=model, seed=101)
    assert first[0].importances() == reverse[1].importances()
    assert (
        first[0].importances()
        == explain_random(["good bad"], model=model, seed=101)[0].importances()
    )
    assert (
        first[0].importances()
        != explain_random(["good bad"], model=model, seed=102)[0].importances()
    )
    assert first[0].predicted_label == 0 and first[0].metadata["target_index"] == 0
    assert random.getstate() == before_python
    after_numpy = np.random.get_state()
    np.testing.assert_array_equal(after_numpy[1], before_numpy[1])
    assert after_numpy[2:] == before_numpy[2:]


def test_random_text_only_compatibility_and_unicode_offsets():
    result = explain_random(["Żółć Żółć 😀"], seed=101)[0]
    assert result.words() == ["Żółć", "Żółć", "😀"]
    assert [(a.start, a.end) for a in result.attributions] == [(0, 4), (5, 9), (10, 11)]
    assert result.predicted_label is None


@pytest.mark.parametrize("method", [explain_occlusion, explain_random])
def test_empty_batch_and_empty_words(method):
    model = CountModel()
    call = (
        (lambda texts: method(texts, model=model))
        if method is explain_random
        else (lambda texts: method(model, texts))
    )
    assert call([]) == []
    assert call([""])[0].attributions == []


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "pad"},
        {"mode": "mask"},
        {"batch_size": 0},
        {"target": -1},
        {"target": 2},
        {"target": True},
    ],
)
def test_occlusion_rejects_invalid_configuration(options):
    with pytest.raises(ValueError):
        explain_occlusion(CountModel(), ["good"], **options)


@pytest.mark.parametrize(
    "probabilities", [[[0.4, 0.4]], [[np.nan, np.nan]], [[-0.1, 1.1]], [[0.5, 0.5], [0.5, 0.5]]]
)
def test_invalid_probability_contract_is_rejected(probabilities):
    class Invalid:
        def predict_proba(self, texts):
            return np.array(probabilities)

    with pytest.raises(ValueError):
        explain_occlusion(Invalid(), ["good"])


@pytest.mark.parametrize("family", ["bilstm", "transformer"])
@pytest.mark.parametrize("dataset", ["sst2", "snli", "polemo2", "cdsc_e"])
def test_real_adapters_visible_words_match_ig_and_keep_predictions(family, dataset):
    from explain.ig import explain_ig

    wrapper = (
        wrapper_for(dataset, max_len=5) if family == "bilstm" else tiny_wrapper(dataset, max_len=6)
    )
    item = (
        "good film Żółć dobry film hidden suffix"
        if dataset in {"sst2", "polemo2"}
        else ("kot śpi p p p p", "pies biega h h h h")
    )
    before = wrapper.predict_proba([item])
    ig = explain_ig(wrapper, [item], backend="own", n_steps=2)[0]
    occlusion = explain_occlusion(wrapper, [item])[0]
    baseline = explain_random([item], model=wrapper, seed=101)[0]
    assert occlusion.words() == baseline.words() == ig.words()
    assert [(a.start, a.end, a.segment) for a in occlusion.attributions] == [
        (a.start, a.end, a.segment) for a in ig.attributions
    ]
    assert occlusion.metadata["input_coverage"]["truncated"] is True
    assert np.isfinite(occlusion.importances()).all()
    np.testing.assert_allclose(wrapper.predict_proba([item]), before, atol=1e-7)


def test_hidden_suffix_is_never_exposed_by_occlusion():
    wrapper = wrapper_for(max_len=2)
    original = wrapper.predict_proba
    calls = []

    def recorded(texts):
        calls.extend(texts)
        return original(texts)

    wrapper.predict_proba = recorded
    result = explain_occlusion(wrapper, ["dobry film hidden suffix"])[0]
    assert result.words() == ["dobry", "film"]
    assert calls[0] == "dobry film hidden suffix"
    assert all("hidden" not in text and "suffix" not in text for text in calls[1:])


def test_native_transformer_mask_is_used_when_available():
    wrapper = tiny_wrapper()
    result = explain_occlusion(wrapper, ["good film"], mode="mask")[0]
    assert result.metadata["mask_token"] == wrapper.tokenizer.mask_token


@pytest.mark.parametrize(
    "item,dataset,max_len,expected",
    [
        ("good film [MASK]", "sst2", 12, [" film [MASK]", "good  [MASK]"]),
        (("[MASK]", "good film"), "snli", 12, [("[MASK]", " film"), ("[MASK]", "good ")]),
        ("good [MASK] film hidden", "sst2", 4, [" [MASK]"]),
    ],
)
def test_occlusion_preserves_visible_structural_markers(item, dataset, max_len, expected):
    wrapper = tiny_wrapper(dataset, max_len=max_len)
    original = wrapper.predict_proba
    calls = []

    def recorded(texts):
        calls.extend(texts)
        return original(texts)

    wrapper.predict_proba = recorded
    explain_occlusion(wrapper, [item])
    assert calls[1:] == expected


def test_generic_occlusion_preserves_trailing_whitespace():
    model = CountModel()
    explain_occlusion(model, ["good bad  "])
    assert model.calls[1] == [" bad  ", "good   "]


@pytest.mark.parametrize("ends", [{"text": 3}, {"text": 100}, {"text": True}, {"premise": 4}])
def test_invalid_visible_cutoffs_cannot_hide_scored_words_or_escape_input(ends):
    from common.perturbations import input_words, perturb_input

    with pytest.raises(ValueError):
        perturb_input("good [MASK] hidden", [0], words=input_words("good"), visible_ends=ends)
