"""Audit an atomic diagnostic snapshot without locking or changing the active queue."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ig_diagnostic_runner import snapshot, validate_record
from eval.ig_outcomes import evaluate_accepted
from eval.ig_refinement_audit import audit_refinement
from neural.bilstm_ig_validation import fingerprint, verify_plan
from scripts.run_bilstm_ig_diagnostics import (
    BUDGET_PATH,
    FIXED_PATH,
    GAUSS_PATH,
    PLAN_PATH,
    REFINEMENT_PATH,
    load,
    references_for,
    verify,
    verify_budget,
    verify_fixed,
    verify_gauss,
    verify_refinement,
)


def read_indexed_records(directory, plan, audit):
    """Capture one index version; ignore newer, possibly not-yet-indexed case files.

    The writer publishes immutable complete cases before atomically replacing the
    index. Reading that index once gives a coherent historical snapshot even when
    a new case finishes during this audit. No shared writer lock is acquired.
    """
    raw = (directory / "latest.json").read_bytes()
    index = json.loads(raw)
    if index["campaign_id"] != plan["campaign_id"]:
        raise ValueError("Snapshot campaign differs")
    slots = {f"case-{slot}.json": slot for slot in range(len(plan["jobs"]))}
    records = {}
    for name, expected in index["files"].items():
        if name not in slots or fingerprint(directory / name) != expected:
            raise ValueError("Indexed snapshot case changed")
        record = load(directory / name)
        validate_record(record, plan, slots[name], audit)
        records[slots[name]] = record
    summary = snapshot(plan, records, audit)
    if any(index.get(key) != value for key, value in summary.items()):
        raise ValueError("Snapshot coverage differs from audited records")
    return index, records, {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}


def worker_costs(records, origin):
    """Describe worker times separately; timeout times are censored observations."""
    selected = [r for r in records.values() if r["origin"] == origin]
    times = [r["wall_seconds_including_model_load"] for r in selected]
    return {
        "cases": len(times),
        "sum_worker_seconds": sum(times),
        "median_worker_seconds": statistics.median(times) if times else None,
        "timeout_cases": sum(r["status"] == "timeout" for r in selected),
        "interpretation": "observed worker times including load; timeout cost is censored",
    }


def main():
    """Require all 90 attempts by default; explicit partial reports never imply completion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    base = load(ROOT / "results/bilstm_ig_validation_plan.json")
    budget, gauss, fixed, refinement = map(
        load, (BUDGET_PATH, GAUSS_PATH, FIXED_PATH, REFINEMENT_PATH)
    )
    verify_plan(base, ROOT)
    verify_budget(budget, base)
    verify_gauss(gauss, base, budget)
    verify_fixed(fixed, base, gauss)
    verify_refinement(refinement, fixed)
    plan = load(PLAN_PATH)
    verify(plan, base, fixed, refinement)
    references = references_for(budget)

    def audit(record):
        job_id = record["job"]["job_id"]
        reference = references.get(job_id, {}).get("result", {})
        scores = (
            reference["runs"][-1]["token_attributions"]
            if reference.get("diagnostic_passed")
            else None
        )
        return audit_refinement(record, plan, plan["contexts"][job_id], scores)

    directory = ROOT / "results/large/bilstm_ig_diagnostics" / plan["campaign_id"]
    index, records, index_fingerprint = read_indexed_records(directory, plan, audit)
    complete = index["all_cases_attempted"]
    if not complete and not args.allow_partial:
        raise ValueError("Diagnostic campaign unfinished; use --allow-partial for a snapshot")
    rows = []
    for slot, record in sorted(records.items()):
        outcome, _ = validate_record(record, plan, slot, audit)
        r = record.get("result", {})
        rows.append(
            {
                "slot": slot,
                "case_id": outcome.case_id,
                "context": record["context"],
                "origin": record["origin"],
                "status": outcome.status,
                "reasons": outcome.reasons,
                "accessible_score_count": evaluate_accepted(outcome, len),
                "selected_steps": r.get("selected_steps"),
                "completed_levels": [q["n_steps"] for q in r.get("runs", [])],
                "worker_seconds": record["wall_seconds_including_model_load"],
                "time_censored": record["status"] == "timeout",
                "case_fingerprint": index["files"][f"case-{slot}.json"],
            }
        )
    report = {
        "campaign_id": plan["campaign_id"],
        "complete": complete,
        "interpretation": "purposive validation cohort; no population coverage inference",
        "snapshot": {k: v for k, v in index.items() if k != "files"},
        "cases": rows,
        "costs": {origin: worker_costs(records, origin) for origin in ("imported", "measured")},
        "protocol_adopted": False,
        "scientific_metrics_computed": False,
        "inputs": {
            "plan": fingerprint(PLAN_PATH),
            "captured_index": index_fingerprint,
            "analysis_source": fingerprint(Path(__file__)),
        },
    }
    output = ROOT / "results/bilstm_ig_diagnostics_analysis.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "campaign_id": plan["campaign_id"],
                "complete": complete,
                "coverage": index["coverage"],
            }
        )
    )


if __name__ == "__main__":
    main()
