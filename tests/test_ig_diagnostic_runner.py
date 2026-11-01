"""Durable queue checks with real short subprocesses, without neural computation."""

import fcntl
import json

import pytest

from eval.ig_diagnostic_runner import run_queue
from eval.ig_outcomes import audited_outcome
from neural.bilstm_ig_validation import fingerprint


def setup(tmp_path, code, *, timeout=5):
    worker = tmp_path / "worker.py"
    worker.write_text(code)
    jobs = [{"job_id": f"j{i}"} for i in range(3)]
    plan = {
        "campaign_id": "p",
        "runtime": {},
        "jobs": jobs,
        "case_timeout_seconds": timeout,
        "contexts": {j["job_id"]: {"variant": "v", "seed": 42, "target": 0} for j in jobs},
    }
    return plan, tmp_path / "results", worker


def audit(record):
    passed = record.get("result", {}).get("passed", False)
    return audited_outcome(
        record["job"]["job_id"],
        "p",
        execution_status=record["status"],
        passed=passed,
        scores=[0.2] if passed else None,
        failures=[] if passed else ["stability"],
    )


def run(args, **kwargs):
    plan, directory, worker = args
    return run_queue(plan, directory, worker, worker.parent, audit, **kwargs)


SUCCESS = """import json, sys
from pathlib import Path
Path(sys.argv[sys.argv.index('--worker-output')+1]).write_text(json.dumps({'passed': True}))
"""


def test_bounded_resume_pending_and_recovery_of_unindexed_result(tmp_path):
    args = setup(tmp_path, SUCCESS)
    first = run(args, max_new_cases=1)
    assert first["coverage"]["counts"]["accepted"] == 1
    assert first["coverage"]["counts"]["pending"] == 2
    case = args[1] / "case-0.json"
    before = fingerprint(case)
    # Recover after a crash between atomic case publication and index publication.
    (args[1] / "latest.json").unlink()
    recovered = run(args, max_new_cases=0)
    assert recovered["coverage"] == first["coverage"] and fingerprint(case) == before
    second = run(args, max_new_cases=1)
    assert second["coverage"]["counts"]["accepted"] == 2 and fingerprint(case) == before


def test_timeout_is_terminal_and_budget_zero_never_launches_again(tmp_path):
    args = setup(tmp_path, "import time; time.sleep(5)", timeout=0.05)
    first = run(args)
    assert first["coverage"]["counts"]["timeout"] == 1
    before = fingerprint(args[1] / "case-0.json")
    assert run(args, max_new_cases=0)["coverage"] == first["coverage"]
    assert fingerprint(args[1] / "case-0.json") == before


def test_failed_numeric_worker_is_saved_without_scores(tmp_path):
    args = setup(tmp_path, SUCCESS.replace("True", "False"))
    report = run(args)
    record = json.loads((args[1] / "case-0.json").read_text())
    assert report["coverage"]["counts"]["numerical_failure"] == 1
    assert record["outcome"]["scores"] is None


@pytest.mark.parametrize("code", ["raise RuntimeError('broken')", "print('no result')"])
def test_worker_error_is_saved_and_blocks_subsequent_work(tmp_path, code):
    args = setup(tmp_path, code)
    with pytest.raises(RuntimeError, match="Worker error saved"):
        run(args)
    saved = json.loads((args[1] / "case-0.json").read_text())
    assert saved["outcome"]["status"] == "execution_error"
    with pytest.raises(RuntimeError, match="Saved worker error"):
        run(args)
    assert len(list(args[1].glob("case-*.json"))) == 1


def test_imported_failed_outcome_is_preserved_without_recomputation(tmp_path):
    args = setup(tmp_path, "raise RuntimeError('must not run')")
    plan = args[0]
    source = {
        "campaign_id": "p",
        "job": plan["jobs"][0],
        "runtime": {},
        "context": plan["contexts"]["j0"],
        "origin": "imported",
        "status": "timeout",
    }
    first = run(args, imports={0: source}, max_new_cases=0)
    before = fingerprint(args[1] / "case-0.json")
    assert first["imported_cases"] == 1 and first["coverage"]["counts"]["timeout"] == 1
    assert run(args, imports={0: source}, max_new_cases=0) == first
    assert fingerprint(args[1] / "case-0.json") == before


def test_changed_indexed_bytes_and_context_are_rejected(tmp_path):
    args = setup(tmp_path, SUCCESS)
    run(args)
    path = args[1] / "case-0.json"
    record = json.loads(path.read_text())
    record["context"]["target"] = 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="changed"):
        run(args, max_new_cases=0)
    (args[1] / "latest.json").unlink()
    with pytest.raises(ValueError, match="context"):
        run(args, max_new_cases=0)


def test_two_writers_and_negative_budget_are_rejected(tmp_path):
    args = setup(tmp_path, SUCCESS)
    args[1].mkdir()
    with (args[1] / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            run(args)
    with pytest.raises(ValueError):
        run(args, max_new_cases=-1)
