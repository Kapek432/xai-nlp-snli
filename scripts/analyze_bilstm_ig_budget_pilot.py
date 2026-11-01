"""Audit the four larger-budget cases against their immutable 2048-evaluation controls."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural.bilstm_ig_validation import fingerprint, verify_plan
from scripts.analyze_bilstm_ig_validation import criterion_failures
from scripts.pilot_bilstm_ig_budget import PLAN_PATH, verify


def compact(result):
    """Keep every convergence result without silently accepting small residuals."""
    return {
        "passed": result["diagnostic_passed"],
        "target": result["target"],
        "token_stability": result["max_token_difference_between_tolerances"],
        "unique_gradient_evaluations": result["unique_gradient_evaluations"],
        "quadrature": [
            {
                **{k: v for k, v in r["quadrature"].items() if k != "intervals"},
                "convergence_delta": r["convergence_delta"],
            }
            for r in result["runs"]
        ],
    }


def main():
    """Produce a complete, time-censoring-aware pilot comparison without rerunning IG."""
    base = json.loads((ROOT / "results/bilstm_ig_validation_plan.json").read_text())
    pilot = json.loads(PLAN_PATH.read_text())
    verify_plan(base, ROOT)
    verify(pilot, base)
    directory = ROOT / "results/large/bilstm_ig_budget_pilot" / pilot["pilot_id"]
    index_path = directory / "latest.json"
    index = json.loads(index_path.read_text())
    if not index["all_cases_attempted"] or index["attempted_cases"] != 4:
        raise ValueError("Budget pilot unfinished")
    if set(index["files"]) != {f"case-{i}.json" for i in range(4)}:
        raise ValueError("Pilot result inventory differs")
    source = ROOT / "results/large/bilstm_ig_validation" / base["plan_id"]
    rows = []
    for i, job in enumerate(pilot["jobs"]):
        path = directory / f"case-{i}.json"
        if fingerprint(path) != index["files"][path.name]:
            raise ValueError("Indexed pilot case changed")
        record = json.loads(path.read_text())
        if (
            record["pilot_id"] != pilot["pilot_id"]
            or record["source_job"] != job
            or record["runtime"] != pilot["runtime"]
        ):
            raise ValueError("Pilot case context differs")
        control = json.loads((source / f"case-{job['job_id']}.json").read_text())
        model = base["models"][job["model_index"]]
        example = base["cohorts"][model["dataset"]]["examples"][job["example_index"]]
        row = {
            "slot": i,
            "variant": model["variant"],
            "seed": model["seed"],
            "baseline": "pad",
            "example_index": job["example_index"],
            "raw_token_count": example["raw_token_count"],
            "control_seconds": control["wall_seconds_including_model_load"],
            "control": compact(control["result"]),
            "pilot_status": record["status"],
            "pilot_seconds": record["wall_seconds_including_model_load"],
            "pilot_failed_criteria": record["failed_criteria"],
            "case_fingerprint": fingerprint(path),
        }
        if record["status"] == "completed":
            result = record["result"]
            if (
                result["target"] != control["result"]["target"]
                or result["source_split"] != "val"
                or result["validation_row_position"] != example["source_position"]
                or result["baseline"] != "pad"
            ):
                raise ValueError("Target or validation example differs from control")
            if len(result["runs"]) != 2 or any(
                run["quadrature"]["evaluations"] > pilot["max_gradient_evaluations_per_quadrature"]
                for run in result["runs"]
            ):
                raise ValueError("Pilot quadrature inventory or budget differs")
            failures = criterion_failures(result, base["protocol"]["criteria"])
            if failures != record["failed_criteria"] or result["diagnostic_passed"] != (
                not failures
            ):
                raise ValueError("Pilot numerical verdict differs")
            row["pilot"] = compact(result)
            row["completed_wall_ratio"] = row["pilot_seconds"] / row["control_seconds"]
        else:
            row["pilot"] = None
            row["partial_worker_log"] = record["stdout"]
            row["time_censored"] = record["status"] == "timeout"
        rows.append(row)
    passed = sum(r["pilot"] is not None and r["pilot"]["passed"] for r in rows)
    if passed != index["numerically_passed_cases"]:
        raise ValueError("Pilot index success count differs")
    report = {
        "pilot_id": pilot["pilot_id"],
        "source_plan_id": base["plan_id"],
        "complete": True,
        "planned_cases": 4,
        "numerically_passed_cases": passed,
        "timeouts": sum(r["pilot_status"] == "timeout" for r in rows),
        "worker_errors": sum(r["pilot_status"] == "error" for r in rows),
        "source_evaluation_limit": 2048,
        "pilot_evaluation_limit": 8192,
        "case_timeout_seconds": 180,
        "protocol_adopted": False,
        "scope": "four purposively selected budget failures, seed42/PAD; no global inference",
        "runtime": pilot["runtime"],
        "cases": rows,
        "inputs": {
            "pilot_plan": fingerprint(PLAN_PATH),
            "pilot_index": fingerprint(index_path),
            "analysis_source": fingerprint(Path(__file__)),
        },
    }
    (ROOT / "results/bilstm_ig_budget_pilot_analysis.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k not in {"cases", "runtime", "inputs"}}))


if __name__ == "__main__":
    main()
