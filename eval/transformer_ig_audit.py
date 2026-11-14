"""Predeclared numerical checks for the separate Transformer IG convergence audit."""

from __future__ import annotations

import numpy as np

from common.perturbations import top_k_indices
from eval.explanation_store import digest

K_VALUES = (1, 5, 10, 20, 50)
STEPS = (32, 64, 128, 256, 512, 1024, 2048)
PROTOCOL = {
    "version": "transformer_ig_convergence_v1",
    "steps": list(STEPS),
    "integration_method": "gausslegendre",
    "absolute_tolerance": {"logit": 0.01, "probability": 0.001},
    "relative_tolerance": 0.01,
    "relative_denominator_floor": 0.01,
    "word_absolute_tolerance": {"logit": 0.001, "probability": 0.0001},
    "word_relative_tolerance": 0.01,
    "stable_top_k": list(K_VALUES),
    "acceptance": "both_levels_complete_and_word_vector_and_all_top_k_stable",
}


def assess_convergence(
    previous, current, previous_error, current_error, previous_delta, current_delta, *, score
):
    """Require completeness at both levels and stable signed word rankings.

    This is an operational numerical check, not a proof of quadrature accuracy or
    faithfulness. Relative errors use a declared floor near zero output differences.
    """
    left, right = np.asarray(previous, dtype=float), np.asarray(current, dtype=float)
    if (
        score not in PROTOCOL["absolute_tolerance"]
        or left.ndim != 1
        or left.shape != right.shape
        or not left.size
        or not np.isfinite(
            np.r_[left, right, previous_error, current_error, previous_delta, current_delta]
        ).all()
    ):
        raise ValueError("Expected finite aligned nonempty word vectors and valid scale")
    errors = np.abs([previous_error, current_error])
    relative = errors / np.maximum(
        np.abs([previous_delta, current_delta]), PROTOCOL["relative_denominator_floor"]
    )
    complete = bool(
        np.all(errors <= PROTOCOL["absolute_tolerance"][score])
        and np.all(relative <= PROTOCOL["relative_tolerance"])
    )
    max_change = float(np.max(np.abs(right - left)))
    word_limit = PROTOCOL["word_absolute_tolerance"][score] + PROTOCOL[
        "word_relative_tolerance"
    ] * float(np.max(np.abs(right)))
    stable_sets = {
        str(k): set(top_k_indices(left.tolist(), k)) == set(top_k_indices(right.tolist(), k))
        for k in K_VALUES
    }
    stable = max_change <= word_limit
    return {
        "accepted": complete and stable and all(stable_sets.values()),
        "completeness_ok": complete,
        "words_stable": stable,
        "max_word_change": max_change,
        "word_change_limit": word_limit,
        "relative_errors": relative.tolist(),
        "top_k_stable": stable_sets,
    }


def checked_record(envelope: dict, binding: str, example_id: str) -> dict:
    """Reject corrupt or differently bound progress before reusing any example."""
    payload = envelope.get("payload", {})
    if (
        envelope.get("sha256") != digest(payload)
        or payload.get("binding") != binding
        or payload.get("example_id") != example_id
    ):
        raise ValueError("Progress checksum or experiment identity mismatch")
    return payload
