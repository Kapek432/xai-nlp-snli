"""Numerical budget failure cannot be hidden by small residuals or incomplete pairs."""

import copy

import pytest

from neural.bilstm_ig_validation import PROTOCOL
from scripts.analyze_bilstm_ig_validation import criterion_failures, paired_summary, summarize


def result():
    return {
        "runs": [{"quadrature": {"converged": True}, "convergence_delta": 1e-8}] * 2,
        "max_token_difference_between_tolerances": 1e-7,
        "float32_float64_target_logit_difference": 1e-7,
        "finite_difference_checks": [{"relative_difference": 1e-7}],
    }


def test_small_residual_does_not_override_nonconvergence():
    record = result()
    record["runs"] = copy.deepcopy(record["runs"])
    record["runs"][1]["quadrature"]["converged"] = False
    assert criterion_failures(record, PROTOCOL["criteria"]) == ["quadrature_not_converged"]


def test_failures_are_nonexclusive_and_nonfinite_values_fail():
    record = result()
    record["max_token_difference_between_tolerances"] = float("nan")
    record["finite_difference_checks"][0]["relative_difference"] = 0.1
    assert criterion_failures(record, PROTOCOL["criteria"]) == [
        "token_stability",
        "finite_difference",
    ]


def test_paired_baselines_include_discordant_and_failed_pairs():
    rows = []
    for i, (pad, unk) in enumerate([(True, True), (True, False), (False, True), (False, False)]):
        for baseline, passed in [("pad", pad), ("unk", unk)]:
            rows.append(
                {
                    "model_index": 0,
                    "example_index": i,
                    "baseline": baseline,
                    "passed": passed,
                    "target": 0,
                    "seconds": 1,
                }
            )
    paired = paired_summary(rows)
    assert paired["pairs"] == 4
    assert [paired[k] for k in ["both_pass", "pad_only_pass", "unk_only_pass", "neither_pass"]] == [
        1
    ] * 4
    with pytest.raises(ValueError, match="Incomplete"):
        paired_summary(rows[:-1])
    rows[-1]["target"] = 1
    with pytest.raises(ValueError, match="target"):
        paired_summary(rows)


def test_failed_cases_remain_in_timing_denominator():
    values = [
        {"passed": True, "failures": [], "quadrature": [], "seconds": 2},
        {"passed": False, "failures": ["timeout"], "quadrature": [], "seconds": 180},
    ]
    summary = summarize(values)
    assert summary["cases"] == 2 and summary["passed"] == 1
    assert summary["timing"]["sum_seconds"] == 182
