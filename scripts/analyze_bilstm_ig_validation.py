"""Audit all frozen CPU validation cases and compare paired PAD/UNK diagnostics."""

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
from scripts.run_bilstm_ig_validation import read_results


def criterion_failures(result, criteria):
    """Recompute original criteria; a small sum residual cannot override a stopped integral."""
    failures = []
    if not all(r["quadrature"]["converged"] for r in result["runs"]):
        failures.append("quadrature_not_converged")
    if any(
        not math.isfinite(r["convergence_delta"])
        or abs(r["convergence_delta"]) > criteria["absolute_logit_completeness"]
        for r in result["runs"]
    ):
        failures.append("completeness")
    for field, limit, name in (
        ("max_token_difference_between_tolerances", "token_stability", "token_stability"),
        (
            "float32_float64_target_logit_difference",
            "float32_float64_original_logit",
            "prediction_precision_parity",
        ),
    ):
        if not math.isfinite(result[field]) or result[field] > criteria[limit]:
            failures.append(name)
    if any(
        not math.isfinite(r["relative_difference"])
        or r["relative_difference"] > criteria["finite_difference_relative"]
        for r in result["finite_difference_checks"]
    ):
        failures.append("finite_difference")
    return failures


def timing(values):
    """Describe measured case times, without population or GPU extrapolation."""
    return {
        "sum_seconds": sum(values),
        "median_seconds": statistics.median(values),
        "p95_seconds": float(np.percentile(values, 95)),
        "max_seconds": max(values),
    }


def summarize(rows):
    """Use every attempted case in the denominator, including numerical failures."""
    failures = Counter(reason for row in rows for reason in row["failures"])
    stops = Counter(q["stop_reason"] for row in rows for q in row["quadrature"])
    return {
        "cases": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "failure_criteria_nonexclusive": dict(failures),
        "only_quadrature_failure": sum(r["failures"] == ["quadrature_not_converged"] for r in rows),
        "quadrature_stop_reasons": dict(stops),
        "timing": timing([r["seconds"] for r in rows]),
    }


def paired_summary(rows):
    """Match the same model/seed/example; reject mismatched original target classes."""
    pairs = defaultdict(dict)
    for row in rows:
        key = (row["model_index"], row["example_index"])
        if row["baseline"] in pairs[key]:
            raise ValueError("Duplicate paired baseline")
        pairs[key][row["baseline"]] = row
    counts = Counter({"both_pass": 0, "pad_only_pass": 0, "unk_only_pass": 0, "neither_pass": 0})
    time_differences = []
    for pair in pairs.values():
        if set(pair) != {"pad", "unk"}:
            raise ValueError("Incomplete baseline pair")
        pad, unk = pair["pad"], pair["unk"]
        if (
            pad["target"] is not None
            and unk["target"] is not None
            and pad["target"] != unk["target"]
        ):
            raise ValueError("Original target differs between paired baselines")
        outcome = (
            "both_pass"
            if pad["passed"] and unk["passed"]
            else "pad_only_pass"
            if pad["passed"]
            else "unk_only_pass"
            if unk["passed"]
            else "neither_pass"
        )
        counts[outcome] += 1
        time_differences.append(unk["seconds"] - pad["seconds"])
    return {
        "pairs": len(pairs),
        **counts,
        "mean_unk_minus_pad_seconds": statistics.mean(time_differences),
        "timing_caveat": "fixed PAD-before-UNK order; observational costs, no causal speed claim",
    }


def grouped(rows, key):
    """Retain descriptive breakdowns without pooling away hard variants."""
    groups = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return {group: summarize(values) for group, values in sorted(groups.items())}


def audit(plan, directory):
    """Verify every indexed byte and recompute all 540 numerical verdicts."""
    index = json.loads((directory / "latest.json").read_text())
    if not index["all_cases_attempted"] or index["remaining_cases"] != 0:
        raise ValueError("Validation queue is unfinished")
    records = read_results(directory, plan, index["runtime"])
    if set(records) != {job["job_id"] for job in plan["jobs"]} or set(index["files"]) != {
        f"case-{key}.json" for key in records
    }:
        raise ValueError("Final result inventory differs from the full plan")
    rows = []
    for job in plan["jobs"]:
        saved = records[job["job_id"]]
        model = plan["models"][job["model_index"]]
        example = plan["cohorts"][model["dataset"]]["examples"][job["example_index"]]
        row = {
            "job_id": job["job_id"],
            "model_index": job["model_index"],
            "example_index": job["example_index"],
            "baseline": job["baseline"],
            "variant": model["variant"],
            "dataset": model["dataset"],
            "seed": model["seed"],
            "raw_token_count": example["raw_token_count"],
            "status": saved["status"],
            "seconds": saved["wall_seconds_including_model_load"],
            "target": None,
            "quadrature": [],
            "passed": False,
        }
        if saved["status"] == "completed":
            result = saved["result"]
            if (
                result["source_split"] != "val"
                or result["baseline"] != job["baseline"]
                or result["validation_row_position"] != example["source_position"]
                or len(result["runs"]) != 2
            ):
                raise ValueError("Result source or method differs from planned case")
            for run, config in zip(result["runs"], plan["protocol"]["quadrature"], strict=True):
                q = run["quadrature"]
                if (
                    q["tolerance"] != config["tolerance"]
                    or q["evaluations"]
                    > plan["protocol"]["max_gradient_evaluations_per_quadrature"]
                ):
                    raise ValueError("Executed tolerance or budget differs")
            row.update(
                failures=criterion_failures(result, plan["protocol"]["criteria"]),
                target=result["target"],
                retained_token_count=result["token_count"],
                token_stability=result["max_token_difference_between_tolerances"],
                quadrature=[
                    {
                        **{k: v for k, v in r["quadrature"].items() if k != "intervals"},
                        "convergence_delta": r["convergence_delta"],
                    }
                    for r in result["runs"]
                ],
            )
            row["passed"] = not row["failures"]
            if row["passed"] != result["diagnostic_passed"]:
                raise ValueError("Saved numerical verdict disagrees with recomputed criteria")
        else:
            row["failures"] = [saved["status"]]
        rows.append(row)
    if sum(r["passed"] for r in rows) != index["numerically_passed_cases"]:
        raise ValueError("Index verdict count differs")
    return rows, index


def plot(rows):
    """Export self-contained scientific plots for the fixed validation stress cohort."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = ROOT / "results/figures/bilstm-ig-validation"
    directory.mkdir(parents=True, exist_ok=True)
    variants = sorted({r["variant"] for r in rows})
    matrix = np.array(
        [
            [
                sum(
                    r["passed"]
                    for r in rows
                    if r["variant"] == variant and r["baseline"] == baseline
                )
                for baseline in ("pad", "unk")
            ]
            for variant in variants
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 9), constrained_layout=True)
    image = ax.imshow(matrix / 18, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1], ["PAD", "UNK"])
    ax.set_yticks(
        range(len(variants)),
        [v.replace("--bilstm--", " / ").replace("--", " / ") for v in variants],
    )
    ax.set_xlabel("Baseline (same six validation inputs and seeds 42/43/44)")
    ax.set_ylabel("Dataset / architecture / embedding")
    for i in range(len(variants)):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{matrix[i, j]}/18",
                ha="center",
                va="center",
                color="white" if matrix[i, j] > 9 else "black",
            )
    fig.colorbar(image, ax=ax, label="Fraction meeting all frozen numerical criteria")
    ax.set_title(
        "BiLSTM IG: strict numerical success\nSource: completed CPU plan e02eeb8228cf, 540 cases"
    )
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"numerical_success.{extension}", dpi=160)
    plt.close(fig)
    labels, values = [], []
    for dataset in ("sst2", "snli", "polemo2", "cdsc_e"):
        for baseline in ("pad", "unk"):
            labels.append(f"{dataset}\n{baseline.upper()}")
            values.append(
                [
                    r["seconds"]
                    for r in rows
                    if r["dataset"] == dataset and r["baseline"] == baseline
                ]
            )
    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    ax.boxplot(values, tick_labels=labels, showfliers=True)
    ax.set_yscale("log")
    ax.set_ylabel("Case wall seconds (log scale), including worker start and model load")
    ax.set_xlabel("Dataset / baseline; all completed cases, including numerical failures")
    ax.set_title(
        "CPU IG validation cost distribution\n"
        "Source: 540 cases; boxes Q1-Q3, median line, whiskers 1.5 IQR"
    )
    ax.grid(axis="y", alpha=0.2)
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"case_cost.{extension}", dpi=160)
    plt.close(fig)


def main():
    """Generate an audited complete analysis, preserving the frozen success definition."""
    plan_path = ROOT / "results/bilstm_ig_validation_plan.json"
    plan = json.loads(plan_path.read_text())
    verify_plan(plan, ROOT)
    directory = ROOT / "results/large/bilstm_ig_validation" / plan["plan_id"]
    rows, index = audit(plan, directory)
    bi_encoder = [r for r in rows if "--b--" in r["variant"]]
    summary = {
        "plan_id": plan["plan_id"],
        "complete": True,
        "protocol_adopted": False,
        "scope": "descriptive fixed validation stress cohort; no population inference",
        "runtime": index["runtime"],
        "totals": summarize(rows),
        "paired_baselines": paired_summary(rows),
        "paired_by_dataset": {
            dataset: paired_summary([r for r in rows if r["dataset"] == dataset])
            for dataset in plan["cohorts"]
        },
        "architecture_b_diagnostics": {
            "cases": len(bi_encoder),
            "only_quadrature_failure": sum(
                r["failures"] == ["quadrature_not_converged"] for r in bi_encoder
            ),
            "fine_budget_exhausted": sum(
                r["quadrature"][1]["stop_reason"] == "evaluation_budget" for r in bi_encoder
            ),
            "max_abs_completeness_delta": max(
                abs(q["convergence_delta"]) for r in bi_encoder for q in r["quadrature"]
            ),
            "max_token_stability_difference": max(r["token_stability"] for r in bi_encoder),
            "fine_estimated_l1_error_range": [
                min(r["quadrature"][1]["estimated_l1_error"] for r in bi_encoder),
                max(r["quadrature"][1]["estimated_l1_error"] for r in bi_encoder),
            ],
        },
        "by_baseline": grouped(rows, "baseline"),
        "by_dataset": grouped(rows, "dataset"),
        "by_variant": grouped(rows, "variant"),
        "by_seed": grouped(rows, "seed"),
        "by_length_rank": grouped(rows, "example_index"),
        "variant_baseline": {
            variant: {
                baseline: summarize(
                    [r for r in rows if r["variant"] == variant and r["baseline"] == baseline]
                )
                for baseline in ("pad", "unk")
            }
            for variant in sorted({r["variant"] for r in rows})
        },
        "inputs": {
            "plan": fingerprint(plan_path),
            "final_index": fingerprint(directory / "latest.json"),
            "case_files": index["files"],
            "analysis_source": fingerprint(Path(__file__)),
        },
        "cases": rows,
    }
    (ROOT / "results/bilstm_ig_validation_analysis.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    plot(rows)
    print(json.dumps({"totals": summary["totals"], "paired": summary["paired_baselines"]}))


if __name__ == "__main__":
    main()
