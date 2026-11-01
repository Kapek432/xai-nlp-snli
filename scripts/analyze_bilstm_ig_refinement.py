"""Audit bounded refinement traces, retaining max-resolution and timeout outcomes."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from explain.gauss_refinement_diagnostic import refinement_pair
from neural.bilstm_ig_validation import fingerprint, verify_plan
from scripts.pilot_bilstm_ig_budget import PLAN_PATH as BUDGET_PATH
from scripts.pilot_bilstm_ig_budget import verify as verify_budget
from scripts.pilot_bilstm_ig_gauss import PLAN_PATH as GAUSS_PATH
from scripts.pilot_bilstm_ig_gauss import verify as verify_gauss
from scripts.pilot_bilstm_ig_refinement import PLAN_PATH, verify
from scripts.run_bilstm_ig_gauss_validation import PLAN_PATH as B_PATH
from scripts.run_bilstm_ig_gauss_validation import verify as verify_b


def parse_events(stdout):
    """Recover complete structured progress lines without treating partial work as success."""
    events = []
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get("event") in {"level_started", "level_completed"}:
            events.append(value)
    return events


def main():
    """Compare five fresh attempts with their immutable fixed-rule controls."""
    base = json.loads((ROOT / "results/bilstm_ig_validation_plan.json").read_text())
    budget = json.loads(BUDGET_PATH.read_text())
    gauss = json.loads(GAUSS_PATH.read_text())
    campaign = json.loads(B_PATH.read_text())
    pilot = json.loads(PLAN_PATH.read_text())
    verify_plan(base, ROOT)
    verify_budget(budget, base)
    verify_gauss(gauss, base, budget)
    verify_b(campaign, base, gauss)
    verify(pilot, campaign)
    directory = ROOT / "results/large/bilstm_ig_refinement_pilot" / pilot["pilot_id"]
    index_path = directory / "latest.json"
    index = json.loads(index_path.read_text())
    if not index["all_cases_attempted"] or index["attempted_cases"] != 5:
        raise ValueError("Refinement pilot unfinished")
    if set(index["files"]) != {f"case-{i}.json" for i in range(5)}:
        raise ValueError("Pilot inventory differs")
    source = ROOT / "results/large/bilstm_ig_gauss_B_validation" / campaign["pilot_id"]
    references = {
        job["job_id"]: json.loads(
            (
                ROOT
                / "results/large/bilstm_ig_budget_pilot"
                / budget["pilot_id"]
                / f"case-{i}.json"
            ).read_text()
        )
        for i, job in enumerate(budget["jobs"])
    }
    rows = []
    for slot, job in enumerate(pilot["jobs"]):
        path = directory / f"case-{slot}.json"
        if fingerprint(path) != index["files"][path.name]:
            raise ValueError("Refinement result changed")
        record = json.loads(path.read_text())
        if record["status"] not in {"completed", "timeout", "error"}:
            raise ValueError("Unknown worker status")
        source_slot = pilot["source_slots"][slot]
        old = json.loads((source / f"case-{source_slot}.json").read_text())
        if (
            record["pilot_id"] != pilot["pilot_id"]
            or record["source_job"] != job
            or record["runtime"] != pilot["runtime"]
        ):
            raise ValueError("Refinement context differs")
        model = base["models"][job["model_index"]]
        example = base["cohorts"][model["dataset"]]["examples"][job["example_index"]]
        row = {
            "slot": slot,
            "variant": model["variant"],
            "seed": model["seed"],
            "example_index": job["example_index"],
            "raw_token_count": example["raw_token_count"],
            "selection_reason": pilot["selection_reasons"][slot],
            "control_passed": old["result"]["diagnostic_passed"],
            "control_seconds": old["wall_seconds_including_model_load"],
            "status": record["status"],
            "seconds": record["wall_seconds_including_model_load"],
            "passed": False,
            "events": parse_events(record["stdout"]),
            "case_fingerprint": fingerprint(path),
        }
        if record["status"] == "completed":
            r = record["result"]
            history = r["runs"]
            selected = None
            if (
                r["target"] != old["result"]["target"]
                or r["baseline"] != "pad"
                or r["source_split"] != "val"
                or r["validation_row_position"] != example["source_position"]
            ):
                raise ValueError("Input or target differs")
            if [q["n_steps"] for q in history] != pilot["levels"][: len(history)]:
                raise ValueError("Refinement sequence differs")
            ref = references.get(job["job_id"], {}).get("result", {})
            reference = (
                np.array(ref["runs"][-1]["token_attributions"])
                if ref.get("diagnostic_passed")
                else None
            )
            controls_ok = set(r["controls"]) == {
                "prediction_precision_parity",
                "finite_difference",
                "captum_parity",
            } and all(r["controls"].values())
            if len(r["pair_history"]) != len(history):
                raise ValueError("Pair history length differs")
            for i, q in enumerate(history):
                if not math.isclose(
                    sum(q["token_attributions"]), q["attribution_sum"], abs_tol=1e-8
                ):
                    raise ValueError("Raw sum differs")
                if not math.isclose(
                    q["attribution_sum"] - r["output_delta"], q["convergence_delta"], abs_tol=1e-8
                ):
                    raise ValueError("Completeness differs")
                pair = refinement_pair(
                    history[: i + 1],
                    minimum_fine_steps=pilot["minimum_fine_steps"],
                    completeness_tolerance=pilot["criteria"]["absolute_logit_completeness"],
                    token_tolerance=pilot["criteria"]["token_stability"],
                )
                difference = (
                    None
                    if reference is None
                    else float(np.max(np.abs(np.array(q["token_attributions"]) - reference)))
                )
                ref_ok = (
                    difference is None
                    or difference <= pilot["converged_simpson_reference_token_tolerance"]
                )
                if {**pair, "reference_max_difference": difference, "reference_pass": ref_ok} != r[
                    "pair_history"
                ][i]:
                    raise ValueError("Pair diagnostic differs")
                if selected is None and controls_ok and pair["passed"] and ref_ok:
                    selected = q["n_steps"]
            if selected != r["selected_steps"] or bool(selected) != r["diagnostic_passed"]:
                raise ValueError("Refinement acceptance differs")
            if selected is not None and (
                history[-1]["n_steps"] != selected or r["stop_reason"] != "criteria_met"
            ):
                raise ValueError("Pilot did not stop at first qualifying pair")
            if r["stop_reason"] == "max_resolution" and len(history) != len(pilot["levels"]):
                raise ValueError("Resolution budget was not exhausted")
            row.update(passed=r["diagnostic_passed"], result=r)
        else:
            row.update(result=None, time_censored=record["status"] == "timeout")
        rows.append(row)
    passed = sum(r["passed"] for r in rows)
    if passed != index["numerically_passed_cases"]:
        raise ValueError("Pilot index verdict differs")
    report = {
        "pilot_id": pilot["pilot_id"],
        "complete": True,
        "cases": rows,
        "passed": passed,
        "completed_cases": sum(r["status"] == "completed" for r in rows),
        "timeouts": sum(r["status"] == "timeout" for r in rows),
        "worker_errors": sum(r["status"] == "error" for r in rows),
        "sum_worker_seconds": sum(r["seconds"] for r in rows),
        "rescued_fixed_failures": sum(r["passed"] and not r["control_passed"] for r in rows),
        "preserved_fixed_successes": sum(r["passed"] and r["control_passed"] for r in rows),
        "fixed_success_regressions": sum(not r["passed"] and r["control_passed"] for r in rows),
        "source_90_regraded": False,
        "protocol_adopted": False,
        "interpretation": (
            "five exploratory difficult/control inputs, fresh full-pipeline times; "
            "no population inference"
        ),
        "inputs": {
            "plan": fingerprint(PLAN_PATH),
            "index": fingerprint(index_path),
            "analysis_source": fingerprint(Path(__file__)),
        },
    }
    (ROOT / "results/bilstm_ig_refinement_pilot_analysis.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k not in {"cases", "inputs"}}))


if __name__ == "__main__":
    main()
