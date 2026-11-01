"""Diagnostic adaptive vector Simpson quadrature, separate from production IG."""

from __future__ import annotations

import heapq

import numpy as np


def adaptive_simpson(
    function, *, tolerance=1e-5, panels=16, max_evaluations=12000, total_primitive=None
):
    """Integrate a vector on [0,1] with an L1 error estimate and an explicit budget.

    The estimate is heuristic for smooth functions, not a rigorous error bound.
    Vector errors are measured before summation to avoid cancellation. Endpoints
    are sampled, and exhausting the budget returns converged=False. If supplied,
    total_primitive is the known primitive of the sum of vector coordinates:
    local completeness residuals drive refinement, never rescale the integral.
    """
    if tolerance <= 0 or panels < 1 or max_evaluations < 4 * panels + 1:
        raise ValueError("Invalid adaptive quadrature budget")
    cache = {}

    def evaluate(x):
        if x not in cache:
            value = np.asarray(function(x), dtype=np.float64)
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite path gradient")
            cache[x] = value
        return cache[x]

    counter = 0

    def interval(a, b):
        nonlocal counter
        m = (a + b) / 2
        fa, fm, fb = evaluate(a), evaluate(m), evaluate(b)
        left = (m - a) / 6 * (fa + 4 * evaluate((a + m) / 2) + fm)
        right = (b - m) / 6 * (fm + 4 * evaluate((m + b) / 2) + fb)
        coarse = (b - a) / 6 * (fa + 4 * fm + fb)
        correction = (left + right - coarse) / 15
        error = float(np.abs(correction).sum())
        corrected = left + right + correction
        if total_primitive is not None:
            exact_delta = total_primitive(b) - total_primitive(a)
            if not np.isfinite(exact_delta):
                raise ValueError("Nonfinite primitive")
            error = max(error, abs(float(corrected.sum()) - exact_delta))
        counter += 1
        return (-error, counter, a, b, corrected)

    queue = [interval(i / panels, (i + 1) / panels) for i in range(panels)]
    heapq.heapify(queue)
    total = sum(item[4] for item in queue)
    error = sum(-item[0] for item in queue)
    precision_exhausted = False
    while error > tolerance and len(cache) + 4 <= max_evaluations:
        negative_error, _, a, b, previous = heapq.heappop(queue)
        m = (a + b) / 2
        if m == a or m == b:
            precision_exhausted = True
            heapq.heappush(queue, (negative_error, counter + 1, a, b, previous))
            break
        left, right = interval(a, m), interval(m, b)
        total += left[4] + right[4] - previous
        error = max(0.0, error + negative_error - left[0] - right[0])
        heapq.heappush(queue, left)
        heapq.heappush(queue, right)
    return total, {
        "converged": error <= tolerance,
        "stop_reason": (
            "tolerance_met"
            if error <= tolerance
            else "machine_precision"
            if precision_exhausted
            else "evaluation_budget"
        ),
        "estimated_l1_error": error,
        "evaluations": len(cache),
        "tolerance": tolerance,
        "intervals": sorted([[v[2], v[3], -v[0]] for v in queue]),
    }
