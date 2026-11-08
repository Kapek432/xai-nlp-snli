"""Validation cohorts must ignore labels; frozen plans and saved attempts must not drift."""

import json

import pandas as pd
import pytest

from neural.bilstm_ig_validation import digest, select_cohort, verify_plan
from scripts.run_bilstm_ig_validation import read_results, save_index


def test_length_cohort_is_label_blind_unique_and_includes_extremes():
    frame = pd.DataFrame({"text": ["word " * n for n in range(1, 20)], "label": [0] * 19})
    frame = pd.concat([frame, frame.iloc[:2], pd.DataFrame({"text": [""], "label": [1]})])
    selected = select_cohort(frame, "sst2")
    frame["label"] = 99
    assert select_cohort(frame, "sst2") == selected
    assert len({r["example_id"] for r in selected}) == 6
    assert [r["raw_token_count"] for r in selected] == [1, 4, 8, 11, 15, 19]


def test_pair_length_counts_both_segments_and_separator():
    frame = pd.DataFrame({"premise": ["p " * n for n in range(1, 7)], "hypothesis": ["h h"] * 6})
    assert [r["raw_token_count"] for r in select_cohort(frame, "snli")] == list(range(4, 10))


def test_too_few_distinct_inputs_rejected():
    with pytest.raises(ValueError, match="Too few"):
        select_cohort(pd.DataFrame({"text": ["same"] * 10}), "sst2")


def test_job_inventory_cannot_be_truncated_even_with_intact_plan_id(tmp_path):
    core = {
        "models": [{"dataset": "sst2"}],
        "cohorts": {"sst2": {"examples": [1]}},
        "protocol": {"baselines": ["pad", "unk"]},
        "sources": {},
    }
    plan = {**core, "plan_id": digest(core), "jobs": []}
    with pytest.raises(ValueError, match="job inventory"):
        verify_plan(plan, tmp_path)


def test_resume_keeps_numerical_failure_and_detects_modified_bytes(tmp_path):
    job = {"job_id": "a"}
    plan = {"plan_id": "plan", "jobs": [job]}
    record = {
        "job": job,
        "plan_id": "plan",
        "runtime": {},
        "status": "completed",
        "result": {"diagnostic_passed": False},
    }
    path = tmp_path / "case-a.json"
    path.write_text(json.dumps(record))
    status = save_index(tmp_path, plan, {}, {"a": record})
    assert status["all_cases_attempted"]
    assert status["numerically_passed_cases"] == 0
    assert not status["protocol_adopted"]
    assert read_results(tmp_path, plan, {}) == {"a": record}
    record["result"]["diagnostic_passed"] = True
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="changed"):
        read_results(tmp_path, plan, {})


def test_timeout_is_persisted_and_not_counted_as_success(tmp_path):
    job = {"job_id": "timeout"}
    plan = {"plan_id": "plan", "jobs": [job]}
    record = {"job": job, "plan_id": "plan", "runtime": {}, "status": "timeout"}
    (tmp_path / "case-timeout.json").write_text(json.dumps(record))
    status = save_index(tmp_path, plan, {}, {"timeout": record})
    assert status["status_counts"] == {"timeout": 1}
    assert status["numerically_passed_cases"] == 0
    assert len(read_results(tmp_path, plan, {})) == 1


def test_real_child_timeout_and_resume_skip_finished_attempt(tmp_path, monkeypatch):
    import subprocess
    import sys

    from scripts import run_bilstm_ig_validation as controller

    original_run = subprocess.run

    def slow_child(command, **options):
        return original_run([sys.executable, "-c", "import time; time.sleep(5)"], **options)

    monkeypatch.setattr(controller.subprocess, "run", slow_child)
    monkeypatch.setattr(controller, "runtime", lambda: {})
    plan = {
        "plan_id": "plan",
        "jobs": [{"job_id": "slow", "model_index": 0, "baseline": "pad"}],
        "models": [{"variant": "fixture", "seed": 42}],
        "protocol": {"case_timeout_seconds": 0.05},
    }
    first = controller.run(plan, tmp_path, 1)
    assert first["status_counts"] == {"timeout": 1}
    before = (tmp_path / "case-slow.json").read_bytes()

    def unexpected_launch(*args, **kwargs):
        raise AssertionError("A saved timeout was repeated")

    monkeypatch.setattr(controller.subprocess, "run", unexpected_launch)
    assert controller.run(plan, tmp_path, 1) == first
    assert (tmp_path / "case-slow.json").read_bytes() == before
