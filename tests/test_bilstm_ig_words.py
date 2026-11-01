"""Source occurrence projection preserves mass, Unicode, segments and numerical gating."""

from copy import deepcopy

import pytest
import torch

from eval.bilstm_ig_words import evaluate_accepted_ig, project_accepted_ig
from eval.ig_outcomes import audited_outcome
from neural.bilstm_ig_validation import digest
from scripts.evaluate_bilstm_ig_words import SETTINGS, validate_saved
from tests.test_biencoder import biencoder


@pytest.fixture
def inputs():
    torch.set_num_threads(1)
    model = biencoder("cdsc_e", max_len=7)
    model.run_id = "projection-test"
    item = ("Żółć kot kot długi koniec", "Żółć nieznane kot koniec")
    batch = model.encode_for_attribution([item])
    scores = [0.0 if w is None else (i + 1) * 0.1 for i, w in enumerate(batch.token_words[0])]
    context = {
        "input_digest": digest(list(item)),
        "run_id": model.run_id,
        "dataset": "cdsc_e",
        "variant": "cdsc_e--bilstm--b--scratch",
        "checkpoint": {"synthetic": True},
        "baseline": "pad",
        "score": "logit",
        "score_layout": "encoded_token_positions",
        "retained_token_count": len(scores),
        "target": int(model.predict_proba([item])[0].argmax()),
    }
    outcome = audited_outcome(
        "case", "protocol", execution_status="completed", passed=True, scores=scores
    )
    return model, item, outcome, context


def project(inputs):
    model, item, outcome, context = inputs
    return project_accepted_ig(
        model, item, outcome, context=context, case_id="case", protocol_id="protocol"
    )


def test_truncated_unicode_repeated_words_and_segment_offsets_preserve_mass(inputs):
    exp = project(inputs)
    model, item, outcome, _ = inputs
    expected = [w for w in model.encode_for_attribution([item]).token_words[0] if w is not None]
    assert [(a.word, a.segment, a.start, a.end) for a in exp.attributions] == [
        (w.text, w.segment, w.start, w.end) for w in expected
    ]
    assert sum(exp.importances()) == pytest.approx(sum(outcome.scores), abs=1e-12)
    assert exp.metadata["structural_max_abs"] == 0
    assert exp.metadata["input_coverage"]["truncated"]
    assert {a.segment for a in exp.attributions} == {"premise", "hypothesis"}
    assert exp.attributions[0].word == "Żółć" and exp.attributions[0].end == 4
    assert exp.attributions[1].word == exp.attributions[2].word == "kot"
    assert exp.attributions[1].start != exp.attributions[2].start


@pytest.mark.parametrize("status", ["completed", "timeout", "error"])
def test_unavailable_cases_never_touch_a_model_or_metric(status):
    outcome = audited_outcome(
        "case", "protocol", execution_status=status, passed=False, failures=["unstable"]
    )
    result = evaluate_accepted_ig(
        None, None, outcome, context=None, case_id="case", protocol_id="protocol", settings=None
    )
    assert result == {"explanation": None, "metric_rows": None, "endpoint_controls": None}


@pytest.mark.parametrize(
    "field,value",
    [
        ("run_id", "other"),
        ("target", 99),
        ("baseline", "unk"),
        ("retained_token_count", 2),
        ("input_digest", "other"),
    ],
)
def test_changed_binding_is_rejected(inputs, field, value):
    inputs[3][field] = value
    with pytest.raises(ValueError):
        project(inputs)


def test_nonzero_structural_mass_is_rejected_instead_of_silently_dropped(inputs):
    model, item, outcome, context = inputs
    scores = list(outcome.scores)
    special = model.encode_for_attribution([item]).special_mask[0].tolist()
    scores[special.index(True)] = 0.01
    changed = audited_outcome(
        "case", "protocol", execution_status="completed", passed=True, scores=scores
    )
    with pytest.raises(ValueError, match="structural"):
        project((model, item, changed, context))


def test_real_biencoder_metrics_keep_target_endpoints_and_protocol_grid(inputs):
    model, item, outcome, context = inputs
    result = evaluate_accepted_ig(
        model,
        item,
        outcome,
        context=context,
        case_id="case",
        protocol_id="protocol",
        settings=deepcopy(SETTINGS),
    )
    assert len(result["metric_rows"]) == 10 and len(result["endpoint_controls"]) == 2
    assert {r["target_index"] for r in result["metric_rows"]} == {context["target"]}
    for r in result["metric_rows"]:
        assert r["comprehensiveness"] == pytest.approx(
            r["original_target_probability"] - r["removed_target_probability"]
        )
        assert r["sufficiency"] == pytest.approx(
            r["original_target_probability"] - r["retained_target_probability"]
        )
        assert r["model_run_id"] == model.run_id
        assert r["input_coverage"]["truncated"]
    assert all(c["comp_at_zero"] == c["suff_at_hundred"] == 0 for c in result["endpoint_controls"])


@pytest.mark.parametrize("change", ["condition", "target", "drop", "selection"])
def test_saved_metric_drift_is_rejected(inputs, change):
    model, item, outcome, context = inputs
    payload = evaluate_accepted_ig(
        model,
        item,
        outcome,
        context=context,
        case_id="case",
        protocol_id="protocol",
        settings=SETTINGS,
    )
    plan = {"plan_id": "metrics", "jobs": [{"job_id": "case"}], "source_cases": {"case-0.json": {}}}
    source = {"context": context}
    record = {
        "plan_id": "metrics",
        "job": plan["jobs"][0],
        "context": context,
        "source_fingerprint": {},
        "numerical_status": "accepted",
        "unavailable_reasons": [],
        "evaluation": payload,
    }
    validate_saved(record, plan=plan, slot=0, source=source, outcome=outcome)
    if change == "condition":
        payload["metric_rows"].pop()
    elif change == "target":
        payload["metric_rows"][0]["target_index"] = 99
    elif change == "drop":
        payload["metric_rows"][0]["sufficiency"] += 0.1
    else:
        payload["metric_rows"][0]["selected_indices"] = []
    with pytest.raises(ValueError):
        validate_saved(record, plan=plan, slot=0, source=source, outcome=outcome)
