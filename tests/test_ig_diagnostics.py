"""IG diagnostics preserve raw completeness and compare like-for-like backends."""

import pytest

from eval.ig_diagnostics import analytical_control, verify_wrapper
from tests.test_ig import AnalyticalModel


def test_exact_linear_control_and_nonlinear_convergence():
    report = analytical_control([2, 8, 32])
    assert report["linear_expected"] == [4.0, 6.0]
    assert all(r["max_exact_error"] < 1e-12 for r in report["linear"])
    assert report["quartic"][0]["absolute_delta"] > report["quartic"][-1]["absolute_delta"]
    assert all(r["max_backend_difference"] < 1e-10 for r in report["quartic"])


def test_wrapper_sweep_preserves_fixed_target_raw_delta_and_input():
    result = verify_wrapper(
        AnalyticalModel(power=4), "1 2", [2, 8, 32], model_id="analytical", dataset_id="sst2"
    )
    assert result["target_index"] == 0 and result["example"] == "1 2"
    assert [r["n_steps"] for r in result["records"]] == [2, 8, 32]
    for row in result["records"]:
        for backend in ["own", "captum"]:
            meta = row[backend]["metadata"]
            assert meta["target_index"] == 0
            assert meta["convergence_delta"] == pytest.approx(
                meta["attribution_sum"] - meta["output_delta"]
            )
        assert row["max_backend_difference"] < 1e-10


def test_invalid_sweeps_fail_before_model_access():
    for steps in ([], [0], [True], [2, 2], [8, 2]):
        with pytest.raises(ValueError):
            verify_wrapper(None, "text", steps, model_id="none", dataset_id="sst2")
