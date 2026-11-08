"""Numerical failures must never silently enter quantitative comparisons."""

import pytest

from eval.ig_outcomes import (
    IgOutcome,
    audited_outcome,
    evaluate_accepted,
    paired_accepted_ids,
    summarize_outcomes,
)


def accepted(case_id="a", protocol="p"):
    return audited_outcome(
        case_id, protocol, execution_status="completed", passed=True, scores=[-0.2, 0.3]
    )


@pytest.mark.parametrize("status", ["completed", "timeout", "error", "pending"])
def test_unavailable_scores_never_reach_metric(status):
    outcome = audited_outcome(
        "a", "p", execution_status=status, passed=False, scores=[99.0], failures=["unstable"]
    )
    assert outcome.scores is None

    def forbidden(scores):
        pytest.fail("Unavailable scores reached the metric")

    assert evaluate_accepted(outcome, forbidden) is None


def test_zero_metric_is_a_real_value_not_a_missing_result():
    assert evaluate_accepted(accepted(), lambda scores: 0.0) == 0.0
    assert evaluate_accepted(accepted(), lambda scores: list(scores)) == [-0.2, 0.3]


@pytest.mark.parametrize("scores", [[], [float("nan")], [float("inf")], [True], ["0.3"]])
def test_invalid_accepted_values_are_rejected(scores):
    with pytest.raises(ValueError):
        audited_outcome("a", "p", execution_status="completed", passed=True, scores=scores)


def test_direct_construction_cannot_attach_scores_to_a_failure():
    with pytest.raises(ValueError):
        IgOutcome("a", "p", "numerical_failure", ("unstable",), (1.0,))


@pytest.mark.parametrize(
    "options",
    [
        {"execution_status": "timeout", "passed": True},
        {"execution_status": "completed", "passed": False},
        {"execution_status": "completed", "passed": 1},
        {"execution_status": "completed", "passed": True, "failures": ["unstable"]},
        {"execution_status": "unknown", "passed": False},
    ],
)
def test_contradictory_or_missing_verdict_is_an_error(options):
    with pytest.raises(ValueError):
        audited_outcome("a", "p", **options)


def test_planned_denominator_includes_failed_timeout_and_missing():
    outcomes = [
        accepted(),
        audited_outcome("b", "p", execution_status="timeout", passed=False),
        audited_outcome(
            "c", "p", execution_status="completed", passed=False, failures=["stability"]
        ),
    ]
    summary = summarize_outcomes(["a", "b", "c", "d"], outcomes, protocol_id="p")
    assert summary["accepted_fraction_of_planned"] == 0.25
    assert summary["counts"] == {
        "accepted": 1,
        "numerical_failure": 1,
        "timeout": 1,
        "execution_error": 0,
        "pending": 1,
    }
    assert summarize_outcomes([], [], protocol_id="p")["accepted_fraction_of_planned"] is None


@pytest.mark.parametrize(
    "planned,outcomes",
    [
        (["a", "a"], []),
        (["a"], [accepted(), accepted()]),
        (["b"], [accepted()]),
        (["a"], [accepted(protocol="other")]),
    ],
)
def test_aggregation_rejects_duplicate_unknown_or_mixed_protocol_ids(planned, outcomes):
    with pytest.raises(ValueError):
        summarize_outcomes(planned, outcomes, protocol_id="p")


def test_paired_comparison_uses_intersection_in_original_order():
    left = [accepted("a"), accepted("b")]
    right = [accepted("b", "q"), accepted("c", "q")]
    assert paired_accepted_ids(["c", "b", "a"], [left, right]) == ["b"]
    assert paired_accepted_ids(["a"], [left[:1], []]) == []
    with pytest.raises(ValueError):
        paired_accepted_ids(["a"], [])
