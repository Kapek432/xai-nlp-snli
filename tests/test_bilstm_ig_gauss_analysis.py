"""Post-hoc token rankings cannot override frozen numerical acceptance gates."""

import pytest

from scripts.analyze_bilstm_ig_gauss_validation import assess, rank_diagnostics


def example():
    checks = {
        "completeness_both": True,
        "token_stability": True,
        "prediction_precision_parity": True,
        "finite_difference": True,
        "captum_parity": True,
        "converged_simpson_reference": None,
    }
    result = {
        "runs": [
            {
                "n_steps": n,
                "token_attributions": [1.0, 2.0],
                "attribution_sum": 3.0,
                "convergence_delta": 0.0,
            }
            for n in (256, 1024)
        ],
        "output_delta": 3.0,
        "token_stability": 0.0,
        "converged_simpson_max_token_difference": None,
        "prediction_precision_difference": 0.0,
        "finite_difference_checks": [{"relative_difference": 0.0}],
        "checks": checks,
        "failed_checks": [],
        "diagnostic_passed": True,
    }
    campaign = {
        "steps": [256, 1024],
        "criteria": {
            "absolute_logit_completeness": 0.01,
            "token_stability": 0.001,
            "float32_float64_original_logit": 1e-4,
            "finite_difference_relative": 0.001,
        },
        "converged_simpson_reference_token_tolerance": 0.001,
    }
    return result, campaign


def test_same_top_set_can_have_changed_signs():
    ranks = rank_diagnostics([2.0, -1.0, 0.0], [-2.0, -1.0, 0.0])
    assert ranks["top_set_equal"] and ranks["shared_top_sign_changes"] == 1
    assert ranks["compared_k"] == 2


def test_top_cutoff_changes_are_not_hidden():
    ranks = rank_diagnostics([5, 4, 3, 2, 1, 0], [5, 4, 3, 2, 0, 1])
    assert not ranks["top_set_equal"] and ranks["top_overlap"] == 0.8


def test_coarse_failure_not_rescued_by_fine_completeness_or_stable_top_set():
    result, campaign = example()
    result["runs"][0].update(
        token_attributions=[1.02, 2.0], attribution_sum=3.02, convergence_delta=0.02
    )
    result["token_stability"] = 0.02
    result["checks"]["completeness_both"] = False
    result["checks"]["token_stability"] = False
    result["failed_checks"] = ["completeness_both", "token_stability"]
    result["diagnostic_passed"] = False
    assessed = assess(result, campaign)
    assert assessed["coarse_completeness_failed"] and not assessed["fine_completeness_failed"]
    assert assessed["ranking_posthoc"]["top_set_equal"] and not assessed["passed"]


def test_stored_stability_must_match_vectors():
    result, campaign = example()
    result["token_stability"] = 0.0001
    with pytest.raises(ValueError, match="stability"):
        assess(result, campaign)
