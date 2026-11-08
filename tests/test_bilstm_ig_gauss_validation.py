"""Full B coverage and outcome-preserving provenance for reused pilot cases."""

import fcntl
import json
from collections import Counter
from pathlib import Path

import pytest

from neural.bilstm_ig_validation import fingerprint
from scripts.run_bilstm_ig_gauss_validation import reused_record, select_jobs, status


def test_complete_90_case_coverage_without_repeating_source_cases():
    root = Path(__file__).resolve().parents[1]
    base = json.loads((root / "results/bilstm_ig_validation_plan.json").read_text())
    gauss = json.loads((root / "results/bilstm_ig_gauss_pilot_plan.json").read_text())
    jobs = select_jobs(base, gauss)
    assert len(jobs) == len({j["job_id"] for j in jobs}) == 90
    assert jobs[:4] == gauss["jobs"]
    counts = Counter(
        (base["models"][j["model_index"]]["variant"], base["models"][j["model_index"]]["seed"])
        for j in jobs
    )
    assert len(counts) == 15 and set(counts.values()) == {6}
    assert {seed for variant, seed in counts} == {42, 43, 44}
    assert len({variant for variant, seed in counts}) == 5
    assert all(
        j["baseline"] == "pad" and "--b--" in base["models"][j["model_index"]]["variant"]
        for j in jobs
    )
    gauss["jobs"][0] = next(j for j in base["jobs"] if j["baseline"] == "unk")
    with pytest.raises(ValueError, match="complete"):
        select_jobs(base, gauss)


def test_reuse_preserves_failed_outcome_and_original_payload():
    job = {"job_id": "same-input-model"}
    original = {
        "pilot_id": "old",
        "source_job": job,
        "runtime": {},
        "status": "completed",
        "result": {"diagnostic_passed": False},
        "wall_seconds_including_model_load": 12,
    }
    campaign = {"pilot_id": "new", "source_gauss_pilot_id": "old", "jobs": [job], "runtime": {}}
    copied = reused_record(original, campaign, 0, {"sha256": "fingerprint", "size": 42})
    assert copied["pilot_id"] == "new" and original["pilot_id"] == "old"
    assert copied["result"] == original["result"] and not copied["result"]["diagnostic_passed"]
    assert copied["wall_seconds_including_model_load"] == 12
    assert copied["imported_from"]["pilot_id"] == "old"
    copied["result"]["diagnostic_passed"] = True
    assert not original["result"]["diagnostic_passed"]


def test_status_can_be_read_while_controller_lock_is_held(tmp_path):
    case = tmp_path / "case-0.json"
    case.write_text('{"status": "completed"}')
    head = tmp_path / "latest.json"
    head.write_text(
        json.dumps(
            {"pilot_id": "campaign", "attempted_cases": 1, "files": {case.name: fingerprint(case)}}
        )
    )
    before = head.read_bytes()
    with (tmp_path / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = status({"pilot_id": "campaign"}, tmp_path)
    assert result["attempted_cases"] == result["imported_cases"] == 1
    assert result["new_cases_attempted"] == 0
    assert head.read_bytes() == before
