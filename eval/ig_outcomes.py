"""Explicit numerical IG outcomes and a gate for conditional diagnostic metrics."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from numbers import Real
from typing import Literal

OutcomeStatus = Literal["accepted", "numerical_failure", "timeout", "execution_error", "pending"]
STATUSES = ("accepted", "numerical_failure", "timeout", "execution_error", "pending")


@dataclass(frozen=True)
class IgOutcome:
    """One audited case; unavailable quantitative scores are represented by None."""

    case_id: str
    protocol_id: str
    status: OutcomeStatus
    reasons: tuple[str, ...]
    scores: tuple[float, ...] | None = None

    def __post_init__(self):
        """Reject contradictory or nonfinite payloads before any metric runs."""
        if (
            not isinstance(self.case_id, str)
            or not self.case_id
            or not isinstance(self.protocol_id, str)
            or not self.protocol_id
            or self.status not in STATUSES
        ):
            raise ValueError("Invalid outcome identity or status")
        if not isinstance(self.reasons, tuple) or any(
            not isinstance(r, str) or not r for r in self.reasons
        ):
            raise ValueError("Reasons must be a tuple of nonempty strings")
        if self.status == "accepted":
            if (
                self.reasons
                or not isinstance(self.scores, tuple)
                or not self.scores
                or any(
                    isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                    for v in self.scores
                )
            ):
                raise ValueError("Accepted outcome requires finite scores and no failures")
        elif self.scores is not None or not self.reasons:
            raise ValueError("Unavailable outcome requires a reason and no quantitative scores")


def audited_outcome(case_id, protocol_id, *, execution_status, passed, scores=None, failures=()):
    """Normalize an already audited verdict without adopting or changing its protocol.

    Failed vectors remain in the source diagnostic record. They are deliberately
    omitted from this quantitative view; no zero, random or alternate method is
    substituted. This function does not itself audit quadrature or input identity.
    """
    if type(passed) is not bool:
        raise ValueError("An explicit audited boolean verdict is required")
    if execution_status == "completed":
        if passed:
            if failures:
                raise ValueError("Accepted verdict contradicts failed checks")
            return IgOutcome(
                case_id, protocol_id, "accepted", (), () if scores is None else tuple(scores)
            )
        if not failures:
            raise ValueError("Numerical failure requires an audited reason")
        return IgOutcome(case_id, protocol_id, "numerical_failure", tuple(failures))
    statuses = {"timeout": "timeout", "error": "execution_error", "pending": "pending"}
    if execution_status not in statuses or passed:
        raise ValueError("Invalid execution status or contradictory verdict")
    reason = {"timeout": "time_limit", "error": "worker_error", "pending": "not_attempted"}
    return IgOutcome(case_id, protocol_id, statuses[execution_status], (reason[execution_status],))


def evaluate_accepted(outcome, metric):
    """Run a diagnostic metric only for accepted scores, otherwise return None.

    The caller must still bind input, target, offsets, model and metric settings.
    None means unavailable, including when the numeric result could otherwise be 0.
    """
    if outcome.status != "accepted":
        return None
    return metric(outcome.scores)


def summarize_outcomes(planned_ids, outcomes, *, protocol_id):
    """Keep the planned denominator, including missing, timed-out and failed cases."""
    planned = list(planned_ids)
    if any(not isinstance(p, str) or not p for p in planned) or len(set(planned)) != len(planned):
        raise ValueError("Invalid or duplicate planned IDs")
    by_id = {}
    for outcome in outcomes:
        if (
            outcome.case_id in by_id
            or outcome.case_id not in planned
            or outcome.protocol_id != protocol_id
        ):
            raise ValueError("Duplicate, unplanned or mixed-protocol outcome")
        by_id[outcome.case_id] = outcome
    counts = Counter(outcome.status for outcome in by_id.values())
    counts["pending"] += len(planned) - len(by_id)
    return {
        "protocol_id": protocol_id,
        "planned": len(planned),
        "counts": {status: counts[status] for status in STATUSES},
        "accepted_fraction_of_planned": counts["accepted"] / len(planned) if planned else None,
        "metric_interpretation": "conditional_on_accepted_cases; no failure imputation",
    }


def paired_accepted_ids(planned_ids, groups):
    """Return the common accepted IDs in planned order for a paired comparison.

    Coverage must also be reported separately for every group. Matching IDs is
    necessary but does not establish matching targets, models or metric settings.
    """
    if not groups:
        raise ValueError("At least one comparison group is required")
    planned = list(planned_ids)
    accepted_sets = []
    for outcomes in groups:
        outcomes = list(outcomes)
        if len({o.protocol_id for o in outcomes}) > 1:
            raise ValueError("Mixed protocols inside a comparison group")
        summarize_outcomes(
            planned, outcomes, protocol_id=outcomes[0].protocol_id if outcomes else "empty"
        )
        accepted_sets.append({o.case_id for o in outcomes if o.status == "accepted"})
    common = set.intersection(*accepted_sets)
    return [case_id for case_id in planned if case_id in common]
