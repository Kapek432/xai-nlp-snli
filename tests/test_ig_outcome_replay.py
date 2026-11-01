"""Replay must reject drift between the audited plan, case bytes and report."""

import json

import pytest

from scripts import prepare_bilstm_ig_outcomes as replay


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "ROOT", tmp_path)
    results = tmp_path / "results"
    job = {"job_id": "input-1"}
    plan = results / "plan.json"
    case = results / "large/family/pilot/case-0.json"
    index = case.parent / "latest.json"
    analysis = results / "analysis.json"
    proof = results / "proof.json"
    write(plan, {"pilot_id": "pilot", "jobs": [job], "runtime": {}})
    write(
        case,
        {
            "pilot_id": "pilot",
            "source_job": job,
            "runtime": {},
            "status": "completed",
            "result": {
                "diagnostic_passed": True,
                "failed_checks": [],
                "runs": [{"token_attributions": [0.2]}],
            },
        },
    )
    write(
        index,
        {
            "pilot_id": "pilot",
            "all_cases_attempted": True,
            "files": {case.name: replay.fingerprint(case)},
        },
    )
    write(
        analysis,
        {
            "campaign_id": "pilot",
            "complete": True,
            "inputs": {"index": replay.fingerprint(index), "plan": replay.fingerprint(plan)},
            "cases": [
                {
                    "slot": 0,
                    "status": "completed",
                    "passed": True,
                    "failed_checks": [],
                    "variant": "v",
                    "seed": 42,
                    "example_index": 0,
                }
            ],
        },
    )
    write(proof, {"complete": True, "analysis_fingerprint": replay.fingerprint(analysis)})
    return {"plan": plan, "case": case, "analysis": analysis}


def call_replay():
    return replay.replay("plan.json", "analysis.json", "proof.json", "family", refined=False)


def test_unchanged_audited_payload_reaches_quantitative_view(inputs):
    outcomes, report = call_replay()
    assert outcomes[0].scores == (0.2,)
    assert report["coverage"]["counts"]["accepted"] == 1


@pytest.mark.parametrize("source", ["plan", "case", "analysis"])
def test_mutated_source_is_rejected_before_metric_access(inputs, source):
    path = inputs[source]
    # Even a valid JSON edit must break the binding to the completed audit.
    value = json.loads(path.read_text())
    value["unexpected_edit"] = True
    write(path, value)
    with pytest.raises(ValueError):
        call_replay()
