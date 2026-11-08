"""Pure stopping gate for a separately versioned bounded Gauss refinement protocol."""

from __future__ import annotations

import math


def refinement_pair(
    history, *, minimum_fine_steps=1024, completeness_tolerance=0.01, token_tolerance=0.001
):
    """Assess only the last two refinements; rejected early levels stay in history.

    This is an empirical stopping diagnostic, not a rigorous quadrature error
    bound. A pair below the minimum resolution never authorizes an explanation.
    """
    if minimum_fine_steps < 1 or completeness_tolerance <= 0 or token_tolerance <= 0:
        raise ValueError("Invalid refinement thresholds")
    if len(history) < 2:
        return {
            "passed": False,
            "checks": {"pair_available": False},
            "max_token_difference": None,
            "assessed_steps": [r["n_steps"] for r in history],
        }
    previous, current = history[-2:]
    if previous["n_steps"] >= current["n_steps"]:
        raise ValueError("Refinement levels must increase")
    a, b = previous["token_attributions"], current["token_attributions"]
    if len(a) != len(b):
        raise ValueError("Attribution shapes changed")
    finite = all(
        math.isfinite(v)
        for v in a + b + [previous["convergence_delta"], current["convergence_delta"]]
    )
    difference = (
        max((abs(x - y) for x, y in zip(a, b, strict=True)), default=0.0) if finite else None
    )
    checks = {
        "pair_available": True,
        "minimum_resolution": current["n_steps"] >= minimum_fine_steps,
        "finite_attributions": finite,
        "completeness_last_pair": finite
        and all(abs(r["convergence_delta"]) <= completeness_tolerance for r in (previous, current)),
        "token_stability_last_pair": difference is not None and difference <= token_tolerance,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "max_token_difference": difference,
        "assessed_steps": [previous["n_steps"], current["n_steps"]],
    }
