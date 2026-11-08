"""The GPU queue keeps all declared model/method seeds and cohort scopes."""

from collections import Counter


def test_complete_plan_is_39_jobs_with_18_fast_and_21_slow():
    from eval.xai_plan import plan_jobs

    fast = plan_jobs("sst2", "fast")
    slow = plan_jobs("sst2", "slow")
    all_jobs = plan_jobs("sst2", "all")
    assert len(fast) == 18 and len(slow) == 21 and len(all_jobs) == 39
    assert Counter(j["training_seed"] for j in all_jobs) == {42: 13, 43: 13, 44: 13}
    assert Counter(j["method"] for j in all_jobs) == {
        "ig": 3,
        "grad_x_input": 3,
        "attention_rollout": 3,
        "occlusion": 3,
        "random": 9,
        "lime": 9,
        "shap": 9,
    }
    assert all(j["split"] == "full" for j in fast)
    assert all(j["split"] == "slow" for j in slow)
    assert (
        len({(j["training_seed"], j["method"], j["method_seed"], j["split"]) for j in all_jobs})
        == 39
    )
    assert {j["method_seed"] for j in all_jobs if j["method"] == "lime"} == {101, 102, 103}


def test_pilot_keeps_validation_separate_from_research():
    import pytest

    from eval.xai_plan import plan_jobs

    pilot = plan_jobs("polemo2", "pilot")
    assert len(pilot) == 7 and {j["training_seed"] for j in pilot} == {42}
    assert all(j["cost_pilot"] and j["limit"] == 10 for j in pilot)
    assert {j["method_seed"] for j in pilot} == {None, 101}
    assert all(not j["cost_pilot"] and j["limit"] is None for j in plan_jobs("polemo2", "all"))
    with pytest.raises(ValueError):
        plan_jobs("sst2", "wrong")
