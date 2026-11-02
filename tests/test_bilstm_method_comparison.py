"""All references use the same native words, fixed targets, and matched-ID contrasts."""

from copy import deepcopy

import pytest
import torch

from eval.bilstm_method_comparison import (
    CONDITIONS,
    evaluate_reference,
    paired_contrast,
    shared_context,
    validate_payload,
)
from neural.bilstm_ig_validation import digest
from scripts.evaluate_bilstm_ig_words import SETTINGS
from tests.test_biencoder import biencoder


@pytest.fixture
def source():
    torch.set_num_threads(1)
    model = biencoder("cdsc_e", max_len=7)
    model.run_id = "tiny"
    item = ("Żółć kot kot koniec", "pies Żółć koniec")
    context = {
        "input_digest": digest(list(item)),
        "run_id": "tiny",
        "dataset": "cdsc_e",
        "variant": "cdsc_e--bilstm--b--scratch",
        "seed": 42,
        "checkpoint": {"sha256": "tiny"},
        "target": int(model.predict_proba([item])[0].argmax()),
    }
    return model, item, context


@pytest.mark.parametrize(
    "condition_id",
    ["random_101", "occlusion_delete", "occlusion_mask", "grad_x_input", "lime_101", "shap_101"],
)
def test_each_applicable_reference_preserves_target_grid_and_native_occurrences(
    source, condition_id
):
    model, item, context = source
    condition = next(c for c in CONDITIONS if c["id"] == condition_id)
    payload = evaluate_reference(model, item, context, condition, SETTINGS)
    validate_payload(payload, context, condition, SETTINGS)
    assert len(payload["metric_rows"]) == 10
    assert payload["explanation"]["metadata"]["target_index"] == context["target"]
    expected = [w for w in model.encode_for_attribution([item]).token_words[0] if w is not None]
    assert [
        (a["word"], a["segment"], a["start"], a["end"])
        for a in payload["explanation"]["attributions"]
    ] == [(w.text, w.segment, w.start, w.end) for w in expected]


def test_reference_seed_is_reproducible_and_bad_context_is_rejected(source):
    model, item, ctx = source
    c = CONDITIONS[1]
    a = evaluate_reference(model, item, ctx, c, SETTINGS)
    b = evaluate_reference(model, item, ctx, c, SETTINGS)
    assert a["explanation"]["attributions"] == b["explanation"]["attributions"]
    ctx["run_id"] = "other"
    with pytest.raises(ValueError):
        evaluate_reference(model, item, ctx, c, SETTINGS)


def test_common_context_does_not_mislabel_probability_methods_as_pad_logit_ig(source):
    ctx = {
        **source[2],
        "baseline": "pad",
        "score": "logit",
        "score_layout": "encoded_token_positions",
        "metric_scope": "raw_token_numerical_diagnostics_only",
    }
    shared = shared_context(ctx)
    assert shared == source[2]
    assert shared["target"] == ctx["target"] and shared["input_digest"] == ctx["input_digest"]


def record(case_id, condition, comp, suff):
    return {
        "context": {
            "run_id": "model",
            "variant": "v",
            "seed": 42,
            "checkpoint": {},
            "input_digest": case_id,
            "target": 1,
        },
        "condition": {"id": condition},
        "evaluation": {
            "explanation": {
                "attributions": [{"word": "żółć", "segment": "hypothesis", "start": 0, "end": 4}]
            },
            "metric_rows": [
                {
                    "removal": "delete",
                    "k_percent": 20,
                    "original_target_probability": 0.8,
                    "comprehensiveness": comp,
                    "sufficiency": suff,
                }
            ],
        },
    }


def test_contrast_uses_intersection_and_keeps_signed_differences():
    left = {"a": record("a", "ig", 0.1, -0.2), "b": record("b", "ig", 0.4, 0.3)}
    right = {"a": record("a", "random_101", 0.3, 0.1), "c": record("c", "random_101", 0.9, 0.9)}
    r = paired_contrast(left, right, removal="delete", k=20)
    assert r["n_common"] == 1 and r["common_case_ids"] == ["a"]
    assert r["excluded_left_ids"] == ["b"] and r["excluded_right_ids"] == ["c"]
    assert r["mean_difference_comprehensiveness"] == pytest.approx(-0.2)
    assert r["mean_difference_sufficiency"] == pytest.approx(-0.3)
    empty = paired_contrast(left, {}, removal="delete", k=20)
    assert empty["n_common"] == 0 and empty["mean_difference_comprehensiveness"] is None


@pytest.mark.parametrize(
    "change", ["input", "target", "spans", "probability", "training_seed", "method_seed"]
)
def test_comparison_rejects_mismatched_paired_context(change):
    left = {"a": record("a", "ig", 0.1, 0.2)}
    right = {"a": record("a", "random_101", 0.2, 0.1)}
    r = right["a"]
    if change == "input":
        r["context"]["input_digest"] = "other"
    elif change == "target":
        r["context"]["target"] = 0
    elif change == "spans":
        r["evaluation"]["explanation"]["attributions"][0]["segment"] = "premise"
    elif change == "probability":
        r["evaluation"]["metric_rows"][0]["original_target_probability"] = 0.7
    elif change == "training_seed":
        r["context"]["seed"] = 43
    else:
        right["b"] = deepcopy(r)
        right["b"]["condition"] = {"id": "random_102"}
    with pytest.raises(ValueError):
        paired_contrast(left, right, removal="delete", k=20)


def test_matrix_keeps_all_90_inputs_for_every_method_including_unavailable_ig(
    tmp_path, monkeypatch
):
    from scripts import compare_bilstm_xai_methods as driver

    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "SOURCES", ())
    word_plan = tmp_path / "word.json"
    word_plan.write_text("{}")
    monkeypatch.setattr(driver, "WORD_PLAN_PATH", word_plan)
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}")
    words = {
        i: {
            "job": {"job_id": f"input-{i}"},
            "context": {"retained_token_count": i + 1},
            "numerical_status": "timeout" if i < 9 else "accepted",
        }
        for i in range(90)
    }
    plan = driver.build_plan({"campaign_id": "source", "runtime": {}}, words, receipt)
    assert len(plan["conditions"]) == 13 and len(plan["jobs"]) == 1170
    assert len({j["job_id"] for j in plan["jobs"]}) == 1170
    for condition in plan["conditions"]:
        assert {
            j["source_slot"] for j in plan["jobs"] if j["condition_id"] == condition["id"]
        } == set(range(90))
    assert {c["seed"] for c in plan["conditions"] if c["method"] == "shap"} == {101, 102, 103}
    assert {c["max_evals"] for c in plan["conditions"] if c["method"] == "shap"} == {2049}
