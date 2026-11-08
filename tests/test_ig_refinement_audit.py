"""Quantitative availability must follow recomputed gates, not a stored pass flag."""

from copy import deepcopy

import pytest

from eval.ig_refinement_audit import audit_refinement
from explain.gauss_refinement_diagnostic import refinement_pair


@pytest.fixture
def case():
    plan = {
        "campaign_id": "p",
        "baseline": "pad",
        "levels": [256, 512, 1024],
        "minimum_fine_steps": 1024,
        "criteria": {
            "absolute_logit_completeness": 0.01,
            "token_stability": 0.001,
            "float32_float64_original_logit": 0.0001,
            "finite_difference_relative": 0.001,
        },
        "converged_simpson_reference_token_tolerance": 0.001,
    }
    context = {
        "target": 1,
        "source_position": 5,
        "input_digest": "input-a",
        "retained_token_count": 2,
    }
    runs = [
        {
            "n_steps": n,
            "token_attributions": [0.1, 0.2],
            "attribution_sum": 0.3,
            "convergence_delta": 0.0,
        }
        for n in plan["levels"]
    ]
    result = {
        "target": 1,
        "baseline": "pad",
        "source_split": "val",
        "validation_row_position": 5,
        "rule": "gausslegendre_refinement",
        "prediction_precision_difference": 0.0,
        "finite_difference_checks": [{"relative_difference": 0.0}],
        "controls": {
            "prediction_precision_parity": True,
            "finite_difference": True,
            "captum_parity": True,
        },
        "runs": runs,
        "output_delta": 0.3,
        "pair_history": [
            {
                **refinement_pair(runs[: i + 1]),
                "reference_max_difference": None,
                "reference_pass": True,
            }
            for i in range(3)
        ],
        "selected_steps": 1024,
        "diagnostic_passed": True,
        "stop_reason": "criteria_met",
    }
    record = {
        "job": {"job_id": "a"},
        "context": deepcopy(context),
        "status": "completed",
        "result": result,
    }
    return record, plan, context


def test_acceptance_requires_all_recomputed_gates(case):
    assert audit_refinement(*case).scores == (0.1, 0.2)


@pytest.mark.parametrize(
    "field,value",
    [("target", 0), ("validation_row_position", 9), ("baseline", "unk"), ("selected_steps", 512)],
)
def test_target_input_baseline_and_stopping_drift_are_rejected(case, field, value):
    case[0]["result"][field] = value
    with pytest.raises(ValueError):
        audit_refinement(*case)


def test_success_flag_cannot_override_failed_captum_control(case):
    case[0]["result"]["controls"]["captum_parity"] = False
    with pytest.raises(ValueError, match="verdict"):
        audit_refinement(*case)


def test_missing_control_cannot_authorize_scores(case):
    del case[0]["result"]["controls"]["finite_difference"]
    with pytest.raises(ValueError, match="Missing numeric controls"):
        audit_refinement(*case)


def test_failed_control_is_retained_without_scores(case):
    r = case[0]["result"]
    r["controls"]["captum_parity"] = False
    r.update(selected_steps=None, diagnostic_passed=False, stop_reason="control_failure")
    outcome = audit_refinement(*case)
    assert outcome.scores is None and outcome.status == "numerical_failure"
    assert "captum_parity" in outcome.reasons


def test_changed_raw_sum_or_reference_cannot_be_hidden(case):
    record, plan, context = case
    with pytest.raises(ValueError, match="gate differs"):
        audit_refinement(record, plan, context, reference=[0.1, 0.2])
    record["result"]["runs"][-1]["token_attributions"][0] += 0.5
    with pytest.raises(ValueError, match="sum differs"):
        audit_refinement(*case)


def test_timeout_cannot_expose_last_incomplete_scores(case):
    case[0]["status"] = "timeout"
    with pytest.raises(ValueError):
        audit_refinement(*case)
    case[0].pop("result")
    outcome = audit_refinement(*case)
    assert outcome.status == "timeout" and outcome.scores is None
