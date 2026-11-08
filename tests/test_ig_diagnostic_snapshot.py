"""Readers must audit one atomic index version while the queue keeps writing."""

import json

import pytest

from eval.ig_diagnostic_runner import snapshot
from eval.ig_outcomes import audited_outcome
from neural.bilstm_ig_validation import fingerprint
from scripts.analyze_bilstm_ig_diagnostics import read_indexed_records, worker_costs


@pytest.fixture
def saved(tmp_path):
    plan = {
        "campaign_id": "p",
        "runtime": {},
        "jobs": [{"job_id": "a"}, {"job_id": "b"}],
        "contexts": {key: {"variant": "v", "seed": 42} for key in ["a", "b"]},
    }

    def audit(record):
        return audited_outcome(
            record["job"]["job_id"], "p", execution_status="timeout", passed=False
        )

    record = {
        "campaign_id": "p",
        "job": plan["jobs"][0],
        "runtime": {},
        "context": plan["contexts"]["a"],
        "status": "timeout",
        "origin": "measured",
        "wall_seconds_including_model_load": 180.0,
    }
    (tmp_path / "case-0.json").write_text(json.dumps(record))
    index = {
        **snapshot(plan, {0: record}, audit),
        "files": {"case-0.json": fingerprint(tmp_path / "case-0.json")},
    }
    (tmp_path / "latest.json").write_text(json.dumps(index))
    return tmp_path, plan, audit


def test_unindexed_new_result_is_excluded_from_captured_snapshot(saved):
    directory, plan, audit = saved
    # A worker may have published another case just before the new index exists.
    (directory / "case-1.json").write_text('{"not_in_captured_index": true}')
    index, records, info = read_indexed_records(directory, plan, audit)
    assert set(records) == {0} and not index["all_cases_attempted"]
    assert index["coverage"]["counts"]["pending"] == 1
    assert info == fingerprint(directory / "latest.json")
    costs = worker_costs(records, "measured")
    assert costs["timeout_cases"] == 1 and costs["sum_worker_seconds"] == 180.0
    assert worker_costs(records, "imported")["median_worker_seconds"] is None


@pytest.mark.parametrize("mutate_case", [True, False])
def test_changed_case_or_incorrect_index_verdict_cannot_be_reported(saved, mutate_case):
    directory, plan, audit = saved
    if mutate_case:
        path = directory / "case-0.json"
        path.write_text(path.read_text() + " ")
    else:
        path = directory / "latest.json"
        value = json.loads(path.read_text())
        value["coverage"]["counts"]["accepted"] = 1
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        read_indexed_records(directory, plan, audit)
