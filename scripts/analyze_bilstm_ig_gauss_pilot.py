"""Audit the fixed-rule pilot without regrading the historical Simpson experiments."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from neural.bilstm_ig_validation import fingerprint, verify_plan
from scripts.pilot_bilstm_ig_budget import PLAN_PATH as BUDGET_PLAN_PATH
from scripts.pilot_bilstm_ig_budget import verify as verify_budget
from scripts.pilot_bilstm_ig_gauss import PLAN_PATH, verify


def summarize_simpson(record):
    """Keep time-censored controls distinct from completed integrals."""
    value = {
        "status": record["status"],
        "wall_seconds": record["wall_seconds_including_model_load"],
    }
    if record["status"] == "completed":
        r = record["result"]
        value.update(
            passed=r["diagnostic_passed"],
            quadrature=[
                {
                    **{k: v for k, v in q["quadrature"].items() if k != "intervals"},
                    "convergence_delta": q["convergence_delta"],
                }
                for q in r["runs"]
            ],
        )
    return value


def main():
    """Check all four case hashes and report evidence under the new gate definition."""
    base = json.loads((ROOT / "results/bilstm_ig_validation_plan.json").read_text())
    budget = json.loads(BUDGET_PLAN_PATH.read_text())
    pilot = json.loads(PLAN_PATH.read_text())
    verify_plan(base, ROOT)
    verify_budget(budget, base)
    verify(pilot, base, budget)
    directory = ROOT / "results/large/bilstm_ig_gauss_pilot" / pilot["pilot_id"]
    head = directory / "latest.json"
    index = json.loads(head.read_text())
    if not index["all_cases_attempted"] or index["attempted_cases"] != 4:
        raise ValueError("Gauss pilot unfinished")
    if set(index["files"]) != {f"case-{i}.json" for i in range(4)}:
        raise ValueError("Gauss inventory differs")
    control_directory = ROOT / "results/large/bilstm_ig_validation" / base["plan_id"]
    reference_directory = ROOT / "results/large/bilstm_ig_budget_pilot" / budget["pilot_id"]
    rows = []
    for slot, job in enumerate(pilot["jobs"]):
        path = directory / f"case-{slot}.json"
        if fingerprint(path) != index["files"][path.name]:
            raise ValueError("Gauss case changed")
        record = json.loads(path.read_text())
        if (
            record["pilot_id"] != pilot["pilot_id"]
            or record["source_job"] != job
            or record["runtime"] != pilot["runtime"]
        ):
            raise ValueError("Gauss context differs")
        control = json.loads((control_directory / f"case-{job['job_id']}.json").read_text())
        reference = json.loads((reference_directory / f"case-{slot}.json").read_text())
        model = base["models"][job["model_index"]]
        example = base["cohorts"][model["dataset"]]["examples"][job["example_index"]]
        row = {
            "slot": slot,
            "variant": model["variant"],
            "seed": model["seed"],
            "baseline": "pad",
            "raw_token_count": example["raw_token_count"],
            "example_index": job["example_index"],
            "simpson_2048": summarize_simpson(control),
            "simpson_8192": summarize_simpson(reference),
            "gauss_status": record["status"],
            "gauss_wall_seconds": record["wall_seconds_including_model_load"],
            "case_fingerprint": fingerprint(path),
        }
        if record["status"] == "completed":
            r = record["result"]
            c = pilot["criteria"]
            if (
                r["target"] != control["result"]["target"]
                or r["source_split"] != "val"
                or r["baseline"] != "pad"
                or r["validation_row_position"] != example["source_position"]
                or [q["n_steps"] for q in r["runs"]] != pilot["steps"]
            ):
                raise ValueError("Gauss target, rule or input differs")
            for q in r["runs"]:
                if not math.isclose(
                    sum(q["token_attributions"]), q["attribution_sum"], abs_tol=1e-8
                ):
                    raise ValueError("Raw token sum differs")
                if not math.isclose(
                    q["attribution_sum"] - r["output_delta"], q["convergence_delta"], abs_tol=1e-8
                ):
                    raise ValueError("Completeness residual differs")
            stability = float(
                np.max(
                    np.abs(
                        np.array(r["runs"][0]["token_attributions"])
                        - np.array(r["runs"][1]["token_attributions"])
                    )
                )
            )
            simpson_difference = None
            if reference.get("result", {}).get("diagnostic_passed"):
                simpson_difference = float(
                    np.max(
                        np.abs(
                            np.array(r["runs"][-1]["token_attributions"])
                            - np.array(reference["result"]["runs"][-1]["token_attributions"])
                        )
                    )
                )
                if not math.isclose(
                    simpson_difference, r["converged_simpson_max_token_difference"], abs_tol=1e-12
                ):
                    raise ValueError("Independent Simpson comparison differs")
            checks = {
                "completeness_both": all(
                    abs(q["convergence_delta"]) <= c["absolute_logit_completeness"]
                    for q in r["runs"]
                ),
                "token_stability": stability <= c["token_stability"],
                "prediction_precision_parity": r["prediction_precision_difference"]
                <= c["float32_float64_original_logit"],
                "finite_difference": max(
                    q["relative_difference"] for q in r["finite_difference_checks"]
                )
                <= c["finite_difference_relative"],
                "captum_parity": r["checks"]["captum_parity"],
                "converged_simpson_reference": None
                if simpson_difference is None
                else simpson_difference <= pilot["converged_simpson_reference_token_tolerance"],
            }
            if (
                checks != r["checks"]
                or all(v for v in checks.values() if v is not None) != r["diagnostic_passed"]
            ):
                raise ValueError("Gauss diagnostic gate differs")
            row.update(
                gauss={k: v for k, v in r.items() if k != "uniform_scan"},
                captum_absolute_bound_sufficient=r["captum_max_raw_difference"]
                <= pilot["captum_parity"]["atol"],
            )
        else:
            row["gauss"] = None
        rows.append(row)
    passed = sum(r["gauss"] is not None and r["gauss"]["diagnostic_passed"] for r in rows)
    if passed != index["numerically_passed_cases"]:
        raise ValueError("Success count differs from index")
    report = {
        "pilot_id": pilot["pilot_id"],
        "complete": True,
        "cases": rows,
        "passed_new_gauss_gates": passed,
        "timeouts": sum(r["gauss_status"] == "timeout" for r in rows),
        "worker_errors": sum(r["gauss_status"] == "error" for r in rows),
        "protocol_adopted": False,
        "accuracy_gates_differ_from_simpson": True,
        "historical_540_verdicts_regraded": False,
        "scope": "four exploratory fixed-rule cases, same seed42/PAD; no global inference",
        "input_fingerprints": {
            "plan": fingerprint(PLAN_PATH),
            "index": fingerprint(head),
            "analysis_source": fingerprint(Path(__file__)),
        },
    }
    (ROOT / "results/bilstm_ig_gauss_pilot_analysis.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k not in {"cases", "input_fingerprints"}}))


if __name__ == "__main__":
    main()
