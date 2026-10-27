"""Analytic comp/suff, aligned source occurrences and fixed original classes."""

import numpy as np
import pytest

from common.interface import Explanation, TokenAttribution
from common.perturbations import input_words
from eval.faithfulness import comprehensiveness, sufficiency
from explain.occlusion import explain_occlusion
from tests.test_gradient_adapter import wrapper_for
from tests.test_perturbation_explainers import CountModel
from tests.test_transformer import tiny_wrapper


def explanation(item, scores, *, target=1, task="sst2"):
    words = input_words(item)
    return Explanation(
        [
            TokenAttribution(w.text, s, w.segment, start=w.start, end=w.end)
            for w, s in zip(words, scores, strict=True)
        ],
        "analytic",
        "count",
        task,
        predicted_label=1,
        metadata={"target_index": target},
    )


def test_known_comp_suff_and_legacy_keys_for_fixed_original_class():
    model = CountModel()
    item = "good bad good"
    exp = explanation(item, [0.15, -0.2, 0.15])
    options = {"k_percents": [0, 1, 50, 100]}
    comp = comprehensiveness(model, [item], [exp], **options)[0]
    suff = sufficiency(model, [item], [exp], **options)[0]
    np.testing.assert_allclose(
        [comp[f"k_{k}"] for k in [0, 1, 50, 100]], [0, 0.15, 0.3, 0.1], atol=1e-12
    )
    np.testing.assert_allclose(
        [suff[f"k_{k}"] for k in [0, 1, 50, 100]], [0.1, -0.05, -0.2, 0], atol=1e-12
    )


def test_combined_records_retain_probabilities_target_counts_and_ranking():
    from eval.faithfulness import evaluate_faithfulness

    item = "good bad good"
    record = evaluate_faithfulness(
        CountModel(), [item], [explanation(item, [0.15, -0.2, 0.15])], k_percents=[50]
    )[0]
    assert record["target_index"] == 1 and record["predicted_label"] == 1
    assert (
        record["selected_indices"] == [0, 2]
        and record["selected_n"] == 2
        and record["visible_n"] == 3
    )
    np.testing.assert_allclose(
        [
            record[k]
            for k in [
                "original_target_probability",
                "removed_target_probability",
                "retained_target_probability",
                "comprehensiveness",
                "sufficiency",
            ]
        ],
        [0.6, 0.3, 0.8, 0.3, -0.2],
    )
    assert record["ranking"] == "signed" and record["example_index"] == 0


def test_explicit_nonpredicted_target_is_not_changed_or_ignored():
    from eval.faithfulness import evaluate_faithfulness

    item = "good bad good"
    exp = explanation(item, [-0.15, 0.2, -0.15], target=0)
    record = evaluate_faithfulness(CountModel(), [item], [exp], k_percents=[1])[0]
    assert record["target_index"] == 0 and record["predicted_label"] == 1
    assert record["selected_indices"] == [1]
    assert record["comprehensiveness"] == pytest.approx(0.2)


def test_absolute_ranking_ties_zeros_and_negative_scores_are_preserved():
    item = "good bad good"
    exp = explanation(item, [0.15, -0.2, 0.15])
    result = comprehensiveness(CountModel(), [item], [exp], k_percents=[1], ranking="absolute")
    assert result[0]["k_1"] == pytest.approx(-0.2)
    exp = explanation(item, [0, 0, 0])
    result = comprehensiveness(CountModel(), [item], [exp], k_percents=[1])
    assert result[0]["k_1"] == pytest.approx(0.15)


def test_mask_nli_preserves_segments_and_occurrence_identity():
    model = CountModel()
    item = ("good bad", "good")
    exp = explanation(item, [1, -1, 1], task="snli")
    result = sufficiency(model, [item], [exp], k_percents=[1], removal="mask", mask_token="[MASK]")
    assert result[0]["k_1"] == pytest.approx(-0.05)
    assert model.calls[-1] == [("good [MASK]", "[MASK]")]


def test_empty_words_and_empty_batch_are_well_defined():
    from eval.faithfulness import evaluate_faithfulness

    model = CountModel()
    assert evaluate_faithfulness(model, [], [], k_percents=[0, 100]) == []
    exp = Explanation([], "analytic", "count", "sst2")
    records = evaluate_faithfulness(model, [""], [exp], k_percents=[0, 100])
    assert all(r["comprehensiveness"] == r["sufficiency"] == 0 for r in records)
    assert len(model.calls) == 1


def test_endpoints_do_not_reencode_original_truncated_text():
    model = wrapper_for(max_len=2)
    item = "dobry film hidden suffix"
    exp = explain_occlusion(model, [item])[0]
    calls, original = [], model.predict_proba

    def recorded(texts):
        calls.extend(texts)
        return original(texts)

    model.predict_proba = recorded
    assert comprehensiveness(model, [item], [exp], k_percents=[0])[0]["k_0"] == 0
    assert sufficiency(model, [item], [exp], k_percents=[100])[0]["k_100"] == 0
    assert calls == [item, item]


@pytest.mark.parametrize(
    "options",
    [
        {"k_percents": []},
        {"k_percents": [1, 1.0]},
        {"k_percents": [-1]},
        {"k_percents": [101]},
        {"k_percents": [float("nan")]},
        {"k_percents": [True]},
        {"removal": "pad"},
        {"removal": "mask"},
        {"ranking": "unknown"},
        {"batch_size": 0},
    ],
)
def test_invalid_evaluation_settings_are_rejected(options):
    item = "good bad good"
    with pytest.raises(ValueError):
        comprehensiveness(
            CountModel(), [item], [explanation(item, [1, 0, 1])], **{"k_percents": [50], **options}
        )


@pytest.mark.parametrize(
    "corruption",
    [
        "missing",
        "duplicate",
        "offset",
        "segment",
        "word",
        "feature",
        "nan",
        "prediction",
        "target",
        "run",
    ],
)
def test_misaligned_or_stale_explanations_cannot_be_scored(corruption):
    item = "good bad good"
    exp = explanation(item, [1, 0, 1])
    attributes = list(exp.attributions)
    if corruption == "missing":
        attributes.pop()
    elif corruption == "duplicate":
        attributes[1] = attributes[0]
    elif corruption == "offset":
        attributes[0] = TokenAttribution("good", 1, "text", start=1, end=5)
    elif corruption == "segment":
        attributes[0] = TokenAttribution("good", 1, "premise", start=0, end=4)
    elif corruption == "word":
        attributes[0] = TokenAttribution("bad", 1, "text", start=0, end=4)
    elif corruption == "feature":
        attributes[0] = TokenAttribution("good", 1, "text", kind="feature", start=0, end=4)
    elif corruption == "nan":
        attributes[0] = TokenAttribution("good", float("nan"), "text", start=0, end=4)
    elif corruption == "prediction":
        exp.predicted_label = 0
    elif corruption == "target":
        exp.metadata["target_index"] = 3
    elif corruption == "run":
        exp.metadata["model_run_id"] = "some-other-run"
    exp.attributions = attributes
    with pytest.raises(ValueError):
        comprehensiveness(CountModel(), [item], [exp], k_percents=[50])


def test_lengths_and_model_dataset_must_match():
    item = "good bad good"
    with pytest.raises(ValueError):
        comprehensiveness(CountModel(), [item], [], k_percents=[50])
    wrapper = tiny_wrapper("polemo2")
    exp = explain_occlusion(wrapper, ["dobry film"], task="sst2")[0]
    with pytest.raises(ValueError, match="dataset|task"):
        comprehensiveness(wrapper, ["dobry film"], [exp], k_percents=[50])


def test_identical_perturbations_are_deduplicated_and_calls_are_bounded():
    from eval.faithfulness import evaluate_faithfulness

    model = CountModel()
    item = "good bad good"
    evaluate_faithfulness(
        model, [item], [explanation(item, [1, 0, 1])], k_percents=[0, 1, 5, 50, 100], batch_size=2
    )
    assert all(len(batch) <= 2 for batch in model.calls)
    assert sum(len(batch) for batch in model.calls) <= 7
    assert len([text for batch in model.calls for text in batch]) == len(
        set(text for batch in model.calls for text in batch)
    )


@pytest.mark.parametrize("dataset", ["sst2", "snli", "polemo2", "cdsc_e"])
@pytest.mark.parametrize("family", ["bilstm", "transformer"])
def test_real_adapters_both_metrics_and_strategies(dataset, family):
    from eval.faithfulness import evaluate_faithfulness

    model = (
        wrapper_for(dataset, max_len=5) if family == "bilstm" else tiny_wrapper(dataset, max_len=6)
    )
    item = (
        "good film Żółć film hidden suffix"
        if dataset in {"sst2", "polemo2"}
        else ("kot śpi p p p", "pies biega h h h")
    )
    before = model.predict_proba([item])
    exp = explain_occlusion(model, [item], task=dataset)[0]
    for strategy in ["delete", "mask"]:
        records = evaluate_faithfulness(
            model, [item], [exp], k_percents=[0, 50, 100], removal=strategy, mask_token="<unk>"
        )
        assert len(records) == 3
        assert records[0]["comprehensiveness"] == records[-1]["sufficiency"] == 0
        assert all(
            np.isfinite(r["comprehensiveness"]) and np.isfinite(r["sufficiency"]) for r in records
        )
        assert all(r["visible_n"] == len(exp.attributions) for r in records)
    np.testing.assert_allclose(model.predict_proba([item]), before, atol=1e-7)


def test_structural_markers_are_fixed_during_comp_and_suff():
    from eval.faithfulness import evaluate_faithfulness

    model = tiny_wrapper("snli", max_len=12)
    item = ("[MASK]", "good film")
    exp = explain_occlusion(model, [item], task="snli")[0]
    calls, original = [], model.predict_proba

    def recorded(texts):
        calls.extend(texts)
        return original(texts)

    model.predict_proba = recorded
    evaluate_faithfulness(model, [item], [exp], k_percents=[0, 50, 100])
    assert all(p == "[MASK]" for p, h in calls)
