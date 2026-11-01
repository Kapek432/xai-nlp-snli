"""Audit full B Gauss validation and retain failed cases in coverage and cost reports."""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from neural.bilstm_ig_validation import fingerprint, verify_plan
from scripts.pilot_bilstm_ig_budget import PLAN_PATH as BUDGET_PATH
from scripts.pilot_bilstm_ig_budget import verify as verify_budget
from scripts.pilot_bilstm_ig_gauss import PLAN_PATH as GAUSS_PATH
from scripts.pilot_bilstm_ig_gauss import verify as verify_gauss
from scripts.run_bilstm_ig_gauss_validation import PLAN_PATH, reused_record, verify


def rank_diagnostics(coarse, fine):
    """Post-hoc token-position diagnostics, never a replacement for frozen gates."""
    eligible = [i for i in range(len(coarse)) if max(abs(coarse[i]), abs(fine[i])) > 1e-12]
    k = min(5, len(eligible))
    a = sorted(eligible, key=lambda i: (-abs(coarse[i]), i))[:k]
    b = sorted(eligible, key=lambda i: (-abs(fine[i]), i))[:k]
    shared = set(a) & set(b)
    return {
        "compared_k": k,
        "top_set_equal": set(a) == set(b),
        "top_order_equal": a == b,
        "top_overlap": len(shared) / k if k else 1.0,
        "shared_top_sign_changes": sum(coarse[i] * fine[i] < 0 for i in shared),
        "relative_l1_difference": sum(abs(x - y) for x, y in zip(coarse, fine, strict=True))
        / max(sum(abs(y) for y in fine), 1e-12),
    }


def assess(result, campaign, reference=None):
    """Recompute the fixed gates and both residuals; do not rescue coarse failures."""
    if [q["n_steps"] for q in result["runs"]] != campaign["steps"]:
        raise ValueError("Quadrature levels differ")
    vectors = [np.asarray(q["token_attributions"]) for q in result["runs"]]
    if vectors[0].shape != vectors[1].shape or not all(np.isfinite(v).all() for v in vectors):
        raise ValueError("Invalid attribution vectors")
    for q in result["runs"]:
        if not math.isclose(sum(q["token_attributions"]), q["attribution_sum"], abs_tol=1e-8):
            raise ValueError("Raw sum differs")
        if not math.isclose(
            q["attribution_sum"] - result["output_delta"], q["convergence_delta"], abs_tol=1e-8
        ):
            raise ValueError("Completeness residual differs")
    stability = float(np.max(np.abs(vectors[0] - vectors[1])))
    if not math.isclose(stability, result["token_stability"], abs_tol=1e-12):
        raise ValueError("Stored token stability differs")
    difference = None
    if reference is not None:
        difference = float(np.max(np.abs(vectors[-1] - reference)))
    stored_difference = result["converged_simpson_max_token_difference"]
    if (difference is None) != (stored_difference is None) or (
        difference is not None and not math.isclose(difference, stored_difference, abs_tol=1e-12)
    ):
        raise ValueError("Reference comparison differs")
    criteria = campaign["criteria"]
    residual_failures = [
        abs(q["convergence_delta"]) > criteria["absolute_logit_completeness"]
        for q in result["runs"]
    ]
    checks = {
        "completeness_both": not any(residual_failures),
        "token_stability": stability <= criteria["token_stability"],
        "prediction_precision_parity": result["prediction_precision_difference"]
        <= criteria["float32_float64_original_logit"],
        "finite_difference": max(
            q["relative_difference"] for q in result["finite_difference_checks"]
        )
        <= criteria["finite_difference_relative"],
        "captum_parity": result["checks"]["captum_parity"],
        "converged_simpson_reference": None
        if difference is None
        else difference <= campaign["converged_simpson_reference_token_tolerance"],
    }
    failures = [k for k, v in checks.items() if v is False]
    passed = all(v for v in checks.values() if v is not None)
    if (
        checks != result["checks"]
        or failures != result["failed_checks"]
        or passed != result["diagnostic_passed"]
    ):
        raise ValueError("Stored gate verdict differs")
    return {
        "passed": passed,
        "failed_checks": failures,
        "coarse_delta": result["runs"][0]["convergence_delta"],
        "fine_delta": result["runs"][1]["convergence_delta"],
        "coarse_completeness_failed": residual_failures[0],
        "fine_completeness_failed": residual_failures[1],
        "token_stability": stability,
        "ranking_posthoc": rank_diagnostics(vectors[0].tolist(), vectors[1].tolist()),
    }


def costs(values):
    """Describe actual worker times without treating imported runs as fresh compute."""
    if not values:
        return None
    return {
        "cases": len(values),
        "sum_seconds": sum(values),
        "median_seconds": statistics.median(values),
        "p95_seconds": float(np.percentile(values, 95)),
        "max_seconds": max(values),
    }


def summarize(rows):
    """Preserve full denominators and distinguish absence of results from success."""
    completed = [r for r in rows if r["status"] == "completed"]
    return {
        "cases": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "failure_checks_nonexclusive": dict(Counter(k for r in rows for k in r["failed_checks"])),
        "coarse_completeness_failed": sum(r["coarse_completeness_failed"] for r in completed),
        "fine_completeness_failed": sum(r["fine_completeness_failed"] for r in completed),
        "coarse_only_completeness_failed": sum(
            r["coarse_completeness_failed"] and not r["fine_completeness_failed"] for r in completed
        ),
        "same_top_set": sum(r["ranking_posthoc"]["top_set_equal"] for r in completed),
        "same_top_order": sum(r["ranking_posthoc"]["top_order_equal"] for r in completed),
        "shared_top_sign_changes": sum(
            r["ranking_posthoc"]["shared_top_sign_changes"] for r in completed
        ),
        "fresh_cost": costs([r["seconds"] for r in rows if not r["reused"]]),
        "imported_historical_cost": costs([r["seconds"] for r in rows if r["reused"]]),
    }


def grouped(rows, key):
    """Keep variant, seed and length effects visible without inferential tests."""
    groups = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return {k: summarize(v) for k, v in sorted(groups.items())}


def plot(rows, campaign):
    """Export complete numerical coverage as a standalone research figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variants = sorted({r["variant"] for r in rows})
    values = np.array(
        [
            [
                sum(r["passed"] for r in rows if r["variant"] == variant and r["seed"] == seed)
                for seed in (42, 43, 44)
            ]
            for variant in variants
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    im = ax.imshow(values / 6, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1, 2], ["42", "43", "44"])
    ax.set_xlabel("Training seed; six fixed validation inputs per cell")
    ax.set_yticks(
        range(len(variants)),
        [v.replace("--bilstm--", " / ").replace("--", " / ") for v in variants],
    )
    ax.set_ylabel("Dataset / architecture / embedding")
    for i in range(len(variants)):
        for j in range(3):
            ax.text(
                j,
                i,
                f"{values[i, j]}/6",
                ha="center",
                va="center",
                color="white" if values[i, j] > 3 else "black",
            )
    fig.colorbar(im, ax=ax, label="Fraction meeting all frozen Gauss diagnostic gates")
    ax.set_title(
        "Gauss 256/1024 / PAD: full B coverage\nSource: 90 stress-cohort cases, plan "
        + campaign["pilot_id"][:12]
    )
    directory = ROOT / "results/figures/bilstm-ig-gauss-B"
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"coverage_by_seed.{extension}", dpi=160)
    plt.close(fig)


def main():
    """Verify all old and new contexts before deciding about unconditional adoption."""
    base = json.loads((ROOT / "results/bilstm_ig_validation_plan.json").read_text())
    budget = json.loads(BUDGET_PATH.read_text())
    gauss = json.loads(GAUSS_PATH.read_text())
    campaign = json.loads(PLAN_PATH.read_text())
    verify_plan(base, ROOT)
    verify_budget(budget, base)
    verify_gauss(gauss, base, budget)
    verify(campaign, base, gauss)
    directory = ROOT / "results/large/bilstm_ig_gauss_B_validation" / campaign["pilot_id"]
    index_path = directory / "latest.json"
    index = json.loads(index_path.read_text())
    expected = {f"case-{i}.json" for i in range(90)}
    if (
        not index["all_cases_attempted"]
        or index["attempted_cases"] != 90
        or set(index["files"]) != expected
    ):
        raise ValueError("B validation incomplete or inventory differs")
    if {p.name for p in directory.glob("case-*.json")} != expected:
        raise ValueError("Extra case files")
    source = ROOT / "results/large/bilstm_ig_gauss_pilot" / gauss["pilot_id"]
    controls = ROOT / "results/large/bilstm_ig_validation" / base["plan_id"]
    control_index = json.loads((controls / "latest.json").read_text())
    reference_directory = ROOT / "results/large/bilstm_ig_budget_pilot" / budget["pilot_id"]
    references = {
        job["job_id"]: json.loads((reference_directory / f"case-{i}.json").read_text())
        for i, job in enumerate(budget["jobs"])
    }
    rows = []
    for slot, job in enumerate(campaign["jobs"]):
        path = directory / f"case-{slot}.json"
        if fingerprint(path) != index["files"][path.name]:
            raise ValueError("Indexed case changed")
        record = json.loads(path.read_text())
        model = base["models"][job["model_index"]]
        example = base["cohorts"][model["dataset"]]["examples"][job["example_index"]]
        if (
            record["pilot_id"] != campaign["pilot_id"]
            or record["source_job"] != job
            or record["runtime"] != campaign["runtime"]
        ):
            raise ValueError("Result context differs")
        if slot < 4:
            name = f"case-{slot}.json"
            original = json.loads((source / name).read_text())
            if record != reused_record(
                original, campaign, slot, campaign["source_case_files"][name]
            ):
                raise ValueError("Imported payload differs from source")
        elif "imported_from" in record:
            raise ValueError("Unexpected imported result")
        row = {
            "slot": slot,
            "source_job_id": job["job_id"],
            "variant": model["variant"],
            "dataset": model["dataset"],
            "seed": model["seed"],
            "example_index": job["example_index"],
            "raw_token_count": example["raw_token_count"],
            "reused": slot < 4,
            "seconds": record["wall_seconds_including_model_load"],
            "status": record["status"],
        }
        if record["status"] == "completed":
            result = record["result"]
            control_path = controls / f"case-{job['job_id']}.json"
            if fingerprint(control_path) != control_index["files"][control_path.name]:
                raise ValueError("Source control changed")
            control = json.loads(control_path.read_text())
            if (
                result["target"] != control["result"]["target"]
                or result["baseline"] != "pad"
                or result["source_split"] != "val"
                or result["validation_row_position"] != example["source_position"]
            ):
                raise ValueError("Target or input differs")
            reference = references.get(job["job_id"], {}).get("result", {})
            tokens = (
                np.array(reference["runs"][-1]["token_attributions"])
                if reference.get("diagnostic_passed")
                else None
            )
            row.update(
                assess(result, campaign, tokens),
                retained_token_count=result["token_count"],
                captum_max_raw_difference=result["captum_max_raw_difference"],
            )
        else:
            row.update(passed=False, failed_checks=[record["status"]])
        rows.append(row)
    totals = summarize(rows)
    if totals["passed"] != index["numerically_passed_cases"]:
        raise ValueError("Verdict count differs")
    decision = {
        "decision": "reject_unconditional_fixed_Gauss_256_1024_for_B",
        "production_default_changed": False,
        "protocol_adopted": False,
        "training_repeat_required": False,
        "automatic_additional_measurements_started": False,
        "allowed_interpretation": (
            "diagnostic results with per-case gates and explicit coverage only"
        ),
        "failed_case_reporting": (
            "retain all 90 cases; unavailable quantitative explanations stay flagged"
        ),
        "open_work": (
            "P4 qualification for quantitative B IG remains open. Predefine and validate a bounded "
            "refinement protocol before unconditional adoption."
        ),
    }
    report = {
        "campaign_id": campaign["pilot_id"],
        "complete": True,
        "totals": totals,
        "decision": decision,
        "by_variant": grouped(rows, "variant"),
        "by_seed": grouped(rows, "seed"),
        "by_length_rank": grouped(rows, "example_index"),
        "by_variant_seed": {
            v: {
                str(seed): summarize([r for r in rows if r["variant"] == v and r["seed"] == seed])
                for seed in (42, 43, 44)
            }
            for v in sorted({r["variant"] for r in rows})
        },
        "posthoc_ranking_note": (
            "absolute-score top-k token positions, zero pairs excluded at 1e-12; "
            "not an acceptance criterion"
        ),
        "inputs": {
            "plan": fingerprint(PLAN_PATH),
            "index": fingerprint(index_path),
            "cases": index["files"],
            "analysis_source": fingerprint(Path(__file__)),
        },
        "cases": rows,
    }
    (ROOT / "results/bilstm_ig_gauss_B_validation_analysis.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (ROOT / "results/bilstm_ig_gauss_B_protocol_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n"
    )
    plot(rows, campaign)
    print(json.dumps({"totals": totals, "decision": decision}))


if __name__ == "__main__":
    main()
