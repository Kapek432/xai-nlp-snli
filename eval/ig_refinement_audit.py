"""Recompute bounded refinement decisions before exposing raw quantitative IG."""

from __future__ import annotations

import math

from eval.ig_outcomes import audited_outcome
from explain.gauss_refinement_diagnostic import refinement_pair


def audit_refinement(record, plan, context, reference=None):
    """Bind target/input and recompute stopping gates; never trust a success flag alone.

    Captum parity is computed inside the source-bound measurement worker on full
    raw tensors. Its boolean is retained; the saved maximum alone cannot recreate
    a relative allclose comparison without those tensors.
    """
    job_id = record["job"]["job_id"]
    if record["context"] != context:
        raise ValueError("Input/model/target context differs")
    status = record["status"]
    if status != "completed":
        if "result" in record:
            raise ValueError("Unfinished worker cannot expose a quantitative result")
        return audited_outcome(job_id, plan["campaign_id"], execution_status=status, passed=False)
    r = record["result"]
    if (
        r["target"] != context["target"]
        or r["baseline"] != plan["baseline"]
        or r["source_split"] != "val"
        or r["validation_row_position"] != context["source_position"]
        or r["rule"] != "gausslegendre_refinement"
    ):
        raise ValueError("Worker attribution context differs")
    c = plan["criteria"]
    controls = r["controls"]
    if not {"prediction_precision_parity", "finite_difference"} <= set(controls):
        raise ValueError("Missing numeric controls")
    if not set(controls) <= {"prediction_precision_parity", "finite_difference", "captum_parity"}:
        raise ValueError("Unknown control")
    if any(type(v) is not bool for v in controls.values()):
        raise ValueError("Control verdict must be boolean")
    difference = r["prediction_precision_difference"]
    finite_checks = r["finite_difference_checks"]
    if not finite_checks:
        raise ValueError("Missing finite-difference controls")
    fd_values = [q["relative_difference"] for q in finite_checks]
    computed_controls = {
        "prediction_precision_parity": math.isfinite(difference)
        and 0 <= difference <= c["float32_float64_original_logit"],
        "finite_difference": all(
            math.isfinite(v) and 0 <= v <= c["finite_difference_relative"] for v in fd_values
        ),
        "captum_parity": controls.get("captum_parity", False),
    }
    if any(controls.get(k) != computed_controls[k] for k in controls):
        raise ValueError("Stored control differs from numeric diagnostic")
    history = r["runs"]
    if history and "captum_parity" not in controls:
        raise ValueError("Missing Captum control for saved attributions")
    if (
        len(history) > len(plan["levels"])
        or [q["n_steps"] for q in history] != plan["levels"][: len(history)]
        or len(r["pair_history"]) != len(history)
    ):
        raise ValueError("Refinement sequence differs")
    selected = None
    last_pair = None
    for i, q in enumerate(history):
        scores = q["token_attributions"]
        if (
            not scores
            or len(scores) != context["retained_token_count"]
            or not all(math.isfinite(v) for v in scores)
        ):
            raise ValueError("Invalid saved attribution vector")
        if not math.isclose(sum(scores), q["attribution_sum"], rel_tol=0, abs_tol=1e-8):
            raise ValueError("Raw attribution sum differs")
        if not math.isclose(
            q["attribution_sum"] - r["output_delta"],
            q["convergence_delta"],
            rel_tol=0,
            abs_tol=1e-8,
        ):
            raise ValueError("Completeness residual differs")
        last_pair = refinement_pair(
            history[: i + 1],
            minimum_fine_steps=plan["minimum_fine_steps"],
            completeness_tolerance=c["absolute_logit_completeness"],
            token_tolerance=c["token_stability"],
        )
        reference_difference = None
        if reference is not None:
            if len(scores) != len(reference):
                raise ValueError("Reference shape differs")
            reference_difference = max(abs(a - b) for a, b in zip(scores, reference, strict=True))
        ref_ok = (
            reference_difference is None
            or reference_difference <= plan["converged_simpson_reference_token_tolerance"]
        )
        if r["pair_history"][i] != {
            **last_pair,
            "reference_max_difference": reference_difference,
            "reference_pass": ref_ok,
        }:
            raise ValueError("Stored refinement gate differs")
        if selected is None and all(computed_controls.values()) and last_pair["passed"] and ref_ok:
            selected = q["n_steps"]
    passed = selected is not None
    if (
        type(r["diagnostic_passed"]) is not bool
        or r["diagnostic_passed"] != passed
        or r["selected_steps"] != selected
    ):
        raise ValueError("Stored numerical verdict differs")
    reason = r["stop_reason"]
    if passed:
        if reason != "criteria_met" or history[-1]["n_steps"] != selected:
            raise ValueError("Did not stop at first accepted pair")
        return audited_outcome(
            job_id,
            plan["campaign_id"],
            execution_status=status,
            passed=True,
            scores=history[-1]["token_attributions"],
        )
    if reason not in {"max_resolution", "control_failure", "nonfinite_attributions"}:
        raise ValueError("Unknown numerical stopping reason")
    if reason == "max_resolution" and len(history) != len(plan["levels"]):
        raise ValueError("Resolution limit was not reached")
    if reason == "control_failure" and all(computed_controls.values()):
        raise ValueError("Control failure contradicts diagnostics")
    failures = [reason] + [k for k, v in computed_controls.items() if not v]
    if last_pair is not None:
        failures += [k for k, v in last_pair["checks"].items() if not v]
        if r["pair_history"][-1]["reference_pass"] is False:
            failures.append("converged_simpson_reference")
    return audited_outcome(
        job_id, plan["campaign_id"], execution_status=status, passed=False, failures=failures
    )
