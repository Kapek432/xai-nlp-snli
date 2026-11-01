"""Refinement can recover early failures without accepting bad or undersampled pairs."""

import pytest

from explain.gauss_diagnostic import nodes_weights
from explain.gauss_refinement_diagnostic import refinement_pair


def level(n, value, delta=0.0):
    return {"n_steps": n, "token_attributions": [value, 1.0], "convergence_delta": delta}


def test_resolution_floor_prevents_premature_acceptance():
    assert not refinement_pair([level(256, 1.0), level(512, 1.0)])["passed"]


def test_refined_pair_can_recover_early_failure_without_deleting_history():
    history = [level(256, 2.0, 0.4), level(512, 1.0), level(1024, 1.0001)]
    result = refinement_pair(history)
    assert result["passed"] and result["assessed_steps"] == [512, 1024]
    assert len(history) == 3 and history[0]["convergence_delta"] == 0.4


def test_fine_completeness_does_not_rescue_bad_previous_level():
    result = refinement_pair([level(1024, 1.0, 0.02), level(2048, 1.0001, 0.0)])
    assert not result["passed"] and not result["checks"]["completeness_last_pair"]


def test_unstable_pair_and_nonfinite_pair_are_rejected():
    assert not refinement_pair([level(512, 1.0), level(1024, 1.1)])["passed"]
    result = refinement_pair([level(512, 1.0), level(1024, float("nan"))])
    assert not result["passed"] and result["max_token_difference"] is None


def test_refinement_levels_must_increase():
    with pytest.raises(ValueError, match="increase"):
        refinement_pair([level(1024, 1.0), level(512, 1.0)])


@pytest.mark.parametrize("steps", [2048, 4096])
def test_additional_rules_have_correct_low_order_moments(steps):
    nodes, weights = nodes_weights(steps)
    for degree in range(7):
        assert float((weights * nodes**degree).sum()) == pytest.approx(1 / (degree + 1), abs=1e-12)
