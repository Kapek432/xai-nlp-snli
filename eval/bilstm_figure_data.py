"""Matched-cohort plot data from immutable B method comparison records."""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict

from eval.bilstm_method_comparison import paired_contrast
from neural.bilstm_ig_validation import fingerprint
from scripts.compare_bilstm_xai_methods import (
    PLAN_PATH,
    ROOT,
    build_plan,
    load,
    source_inputs,
    state,
    validate_recorded,
)


def verified_comparison():
    """Bind the final audit and recheck every raw case without model execution."""
    _, diagnostic, words, receipt = source_inputs()
    plan = load(PLAN_PATH)
    if plan != build_plan(diagnostic, words, receipt):
        raise ValueError("Figure source plan differs")
    proof_path = ROOT / "results/bilstm_method_comparison_completion.json"
    report_path = ROOT / "results/bilstm_method_comparison_analysis.json"
    proof, report = load(proof_path), load(report_path)
    directory = ROOT / "results/large/bilstm_method_comparison" / plan["plan_id"]
    index_path = directory / "latest.json"
    index = load(index_path)
    if (
        not proof["complete"]
        or not report["complete"]
        or not index["complete"]
        or fingerprint(PLAN_PATH) != proof["plan_fingerprint"]
        or fingerprint(index_path) != proof["index_fingerprint"]
        or fingerprint(report_path) != proof["analysis_fingerprint"]
    ):
        raise ValueError("Figure sources differ from final method audit")
    conditions = {c["id"]: c for c in plan["conditions"]}
    records = {}
    for job in plan["jobs"]:
        path = directory / f"case-{job['job_id']}.json"
        if fingerprint(path) != index["files"][path.name]:
            raise ValueError("Figure source record changed")
        record = load(path)
        validate_recorded(
            record, job, conditions[job["condition_id"]], plan, words[job["source_slot"]]
        )
        records[job["job_id"]] = record
    if len(index["files"]) != len(records) or any(
        index[k] != value for k, value in state(plan, records).items()
    ):
        raise ValueError("Figure source coverage differs")
    return (
        plan,
        list(records.values()),
        report,
        {
            "plan": fingerprint(PLAN_PATH),
            "index": fingerprint(index_path),
            "analysis": fingerprint(report_path),
            "completion": fingerprint(proof_path),
        },
    )


def build_group(records, conditions, original_contrasts, settings, *, planned=6, illustrative_k=20):
    """Recompute every curve on exactly the accepted IG IDs, preserving method seeds."""
    context = records[0]["context"]
    variant, seed = context["variant"], context["seed"]
    by_condition = defaultdict(dict)
    for record in records:
        if (record["context"]["variant"], record["context"]["seed"]) != (variant, seed):
            raise ValueError("Plot group mixes training contexts")
        condition_id = record["condition"]["id"]
        case_id = record["job"]["source_case_id"]
        if case_id in by_condition[condition_id]:
            raise ValueError("Duplicate plot case")
        by_condition[condition_id][case_id] = record
    if set(by_condition) != {c["id"] for c in conditions}:
        raise ValueError("Incomplete plot method matrix")
    ig_all = by_condition["ig"]
    if len(ig_all) != planned:
        raise ValueError("Plot planned denominator differs")
    ig = {key: r for key, r in ig_all.items() if r["status"] == "completed"}
    common = sorted(ig)
    if not common:
        raise ValueError("No accepted common inputs for this plot group")
    curves, dots = [], []
    grid = {(r, k) for r in settings["removals"] for k in settings["k_percents"]}
    metric_maps = {}
    for condition in conditions:
        items = by_condition[condition["id"]]
        if set(items) != set(ig_all):
            raise ValueError("Reference planned IDs differ")
        if condition["id"] != "ig" and any(r["status"] != "completed" for r in items.values()):
            raise ValueError("Incomplete reference cannot silently reduce the common plot cohort")
        metric_maps[condition["id"]] = {}
        for case_id in common:
            rows = items[case_id]["evaluation"]["metric_rows"]
            mapped = {(r["removal"], r["k_percent"]): r for r in rows}
            if len(rows) != len(grid) or set(mapped) != grid:
                raise ValueError("Figure metric grid differs")
            metric_maps[condition["id"]][case_id] = mapped
    for condition in conditions:
        condition_id = condition["id"]
        available = {
            key: r for key, r in by_condition[condition_id].items() if r["status"] == "completed"
        }
        for removal in settings["removals"]:
            points = []
            for k in settings["k_percents"]:
                pair = paired_contrast(ig, available, removal=removal, k=k)
                if pair["common_case_ids"] != common:
                    raise ValueError("Figure common IDs changed across conditions")
                values = {
                    m: [metric_maps[condition_id][key][(removal, k)][m] for key in common]
                    for m in ("comprehensiveness", "sufficiency")
                }
                means = {m: statistics.mean(v) for m, v in values.items()}
                points.append({"k_percent": k, "values": values, "means": means})
                if condition_id != "ig":
                    original = original_contrasts[(variant, seed, condition_id, removal, k)]
                    if original["common_case_ids"] != common:
                        raise ValueError("Original audited contrast cohort differs")
                    differences = {}
                    for metric in values:
                        diffs = [
                            metric_maps["ig"][key][(removal, k)][metric] - value
                            for key, value in zip(common, values[metric], strict=True)
                        ]
                        if not math.isclose(
                            statistics.mean(diffs),
                            original[f"mean_difference_{metric}"],
                            rel_tol=0,
                            abs_tol=1e-12,
                        ):
                            raise ValueError("Recomputed paired plot mean differs")
                        differences[metric] = diffs
                    if k == illustrative_k:
                        dots.append(
                            {
                                "condition": condition,
                                "removal": removal,
                                "k_percent": k,
                                "case_ids": common,
                                "differences": differences,
                                "means": {m: statistics.mean(v) for m, v in differences.items()},
                            }
                        )
            curves.append({"condition": condition, "removal": removal, "points": points})
    return {
        "variant": variant,
        "training_seed": seed,
        "dataset": context["dataset"],
        "n_planned": planned,
        "n_common": len(common),
        "common_case_ids": common,
        "ig_statuses": dict(Counter(r["ig_numerical_status"] for r in ig_all.values())),
        "curves": curves,
        "contrasts_at_20": dots,
    }


def build_plot_data(plan, records, report):
    """Produce matched means and empirical difference distributions, without inference."""
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["context"]["variant"], record["context"]["seed"])].append(record)
    originals = {
        (r["variant"], r["training_seed"], r["condition"]["id"], r["removal"], r["k_percent"]): r
        for r in report["paired_contrasts"]
    }
    groups = [
        build_group(rows, plan["conditions"], originals, plan["settings"])
        for _, rows in sorted(grouped.items())
    ]
    if len(groups) != 15 or sum(g["n_common"] for g in groups) != 81:
        raise ValueError("Expected 15 model/seed groups and 81 common source cases")
    return {
        "groups": groups,
        "settings": plan["settings"],
        "conditions": plan["conditions"],
        "planned_inputs": 90,
        "common_inputs": 81,
        "unavailable_ig": 9,
        "illustrative_k": 20,
        "curve_cells": sum(len(c["points"]) for g in groups for c in g["curves"]),
        "illustrative_contrasts": sum(len(g["contrasts_at_20"]) for g in groups),
        "scope": "descriptive purposive val; fixed IG-accepted cohort per model for every curve",
        "uncertainty": "individual paired differences shown; no population CI or pooled seeds",
    }
