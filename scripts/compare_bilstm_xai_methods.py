"""Durable full-method B comparison on the frozen 90-input diagnostic val matrix."""

from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import json
import statistics
import sys
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from common.runs import _write_json
from eval.bilstm_method_comparison import (
    CONDITIONS,
    evaluate_reference,
    paired_contrast,
    shared_context,
    validate_payload,
)
from eval.ig_diagnostic_runner import validate_record
from neural.bilstm import BiLSTMPredictProba
from neural.bilstm_ig_validation import digest, fingerprint
from scripts.evaluate_bilstm_ig_words import PLAN_PATH as WORD_PLAN_PATH
from scripts.evaluate_bilstm_ig_words import (
    SETTINGS,
    metric_plan,
    validate_saved,
    verified_inputs,
)
from scripts.run_bilstm_ig_diagnostics import load

PLAN_PATH = ROOT / "results/bilstm_method_comparison_plan.json"
SOURCES = (
    "scripts/compare_bilstm_xai_methods.py",
    "eval/bilstm_method_comparison.py",
    "explain/random_baseline.py",
    "explain/occlusion.py",
    "explain/grad_x_input.py",
    "explain/lime_expl.py",
    "explain/shap_expl.py",
    "eval/faithfulness.py",
    "explain/perturbation_context.py",
    "common/perturbations.py",
    "common/words.py",
    "eval/xai_plan.py",
)


def source_inputs():
    """Verify all source word metrics and preserve their numerical failures as unavailable."""
    base, diagnostic, index, sources, audit, proof_path = verified_inputs()
    word_plan = load(WORD_PLAN_PATH)
    if word_plan != metric_plan(diagnostic, index, proof_path):
        raise ValueError("Source word metric plan changed")
    receipt_path = ROOT / "results/bilstm_ig_word_metrics_verification.json"
    receipt = load(receipt_path)
    directory = ROOT / "results/large/bilstm_ig_words" / word_plan["plan_id"]
    head = directory / "latest.json"
    word_index = load(head)
    if (
        not receipt["complete"]
        or not word_index["complete"]
        or receipt["index_fingerprint"] != fingerprint(head)
        or receipt["plan_fingerprint"] != fingerprint(WORD_PLAN_PATH)
        or receipt["metric_case_files"] != word_index["files"]
    ):
        raise ValueError("Source word metric receipt differs")
    words = {}
    for slot, source in sources.items():
        path = directory / f"case-{slot}.json"
        if fingerprint(path) != word_index["files"][path.name]:
            raise ValueError("Source IG word record changed")
        record = load(path)
        outcome, _ = validate_record(source, diagnostic, slot, audit)
        validate_saved(record, plan=word_plan, slot=slot, source=source, outcome=outcome)
        words[slot] = record
    return base, diagnostic, words, receipt_path


def build_plan(diagnostic, words, receipt_path):
    """Declare all methods and seeds before querying references; no IG-based input filtering."""
    jobs = []
    source_slots = sorted(
        words,
        key=lambda i: (words[i]["context"]["retained_token_count"], words[i]["job"]["job_id"]),
    )
    for condition in CONDITIONS:
        slots = sorted(words) if condition["method"] == "ig" else source_slots
        for slot in slots:
            core = {
                "condition_id": condition["id"],
                "source_slot": slot,
                "source_case_id": words[slot]["job"]["job_id"],
            }
            jobs.append({"job_id": digest(core), **core})
    if len(jobs) != 1170 or len({j["job_id"] for j in jobs}) != 1170:
        raise ValueError("Require all 13 conditions times 90 source inputs")
    core = {
        "protocol_id": "bilstm_full_method_comparison_val_v1",
        "conditions": list(CONDITIONS),
        "settings": {k: v for k, v in SETTINGS.items() if k != "attribution_score"},
        "diagnostic_campaign_id": diagnostic["campaign_id"],
        "jobs": jobs,
        "source_word_plan": fingerprint(WORD_PLAN_PATH),
        "source_receipt": fingerprint(receipt_path),
        "runtime": {
            **diagnostic["runtime"],
            "packages": {
                name: importlib.metadata.version(name) for name in ("lime", "shap", "scikit-learn")
            },
        },
        "source_word_cases": {str(slot): digest(record) for slot, record in words.items()},
        "sources": {name: fingerprint(ROOT / name) for name in SOURCES},
        "planned_inputs_per_condition": 90,
        "ig_imports": 90,
        "new_reference_explanations": 1080,
        "comparison_policy": "per-variant/training-seed/method-seed checked common IDs; no CIs",
        "production_protocol_adopted": False,
    }
    return {"plan_id": digest(core), **core}


def validate_recorded(record, job, condition, plan, source):
    """Validate identity, source reuse, and metric arithmetic before any publication."""
    if (
        record["plan_id"] != plan["plan_id"]
        or record["job"] != job
        or record["condition"] != condition
        or record["context"] != shared_context(source["context"])
    ):
        raise ValueError("Recorded comparison context differs")
    if condition["method"] == "ig":
        status = "completed" if source["numerical_status"] == "accepted" else "unavailable"
        if (
            record["status"] != status
            or record["evaluation"] != source["evaluation"]
            or record["ig_numerical_status"] != source["numerical_status"]
        ):
            raise ValueError("Imported IG payload or verdict changed")
    elif record["status"] not in {"completed", "error"}:
        raise ValueError("Unknown reference execution status")
    if record["status"] == "completed":
        validate_payload(record["evaluation"], record["context"], condition, plan["settings"])
    elif record["evaluation"] is not None and condition["method"] != "ig":
        raise ValueError("A failed reference cannot expose metrics")


def state(plan, records):
    """Keep planned denominators independently for each method and explanation seed."""
    coverage = []
    for condition in plan["conditions"]:
        counts = Counter(r["status"] for r in records.values() if r["condition"] == condition)
        coverage.append(
            {
                "condition": condition,
                "planned": 90,
                "completed": counts["completed"],
                "unavailable": counts["unavailable"],
                "error": counts["error"],
                "pending": 90 - sum(counts.values()),
            }
        )
    return {
        "plan_id": plan["plan_id"],
        "complete": len(records) == 1170
        and not any(r["status"] == "error" for r in records.values()),
        "saved_jobs": len(records),
        "planned_jobs": 1170,
        "coverage": coverage,
        "production_protocol_adopted": False,
    }


def summarize(plan, records):
    """Compare only matched examples, retaining coverage and training/method seed separation."""
    result = state(plan, records)
    available = [r for r in records.values() if r["status"] == "completed"]
    groups = sorted({(r["context"]["variant"], r["context"]["seed"]) for r in records.values()})
    summaries, contrasts = [], []
    for variant, seed in groups:
        selected = [
            r
            for r in available
            if (r["context"]["variant"], r["context"]["seed"]) == (variant, seed)
        ]
        by_condition = {
            c["id"]: {r["job"]["source_case_id"]: r for r in selected if r["condition"] == c}
            for c in plan["conditions"]
        }
        for condition in plan["conditions"]:
            observed = by_condition[condition["id"]]
            for removal in SETTINGS["removals"]:
                for k in SETTINGS["k_percents"]:
                    rows = [
                        q
                        for r in observed.values()
                        for q in r["evaluation"]["metric_rows"]
                        if q["removal"] == removal and q["k_percent"] == k
                    ]
                    key = {
                        "variant": variant,
                        "training_seed": seed,
                        "condition": condition,
                        "removal": removal,
                        "k_percent": k,
                    }
                    summaries.append(
                        {
                            **key,
                            "n_planned": 6,
                            "n_available": len(rows),
                            **{
                                f"mean_{m}": statistics.mean(r[m] for r in rows) if rows else None
                                for m in ("comprehensiveness", "sufficiency")
                            },
                        }
                    )
                    if condition["method"] != "ig":
                        contrasts.append(
                            {
                                **key,
                                **paired_contrast(
                                    by_condition["ig"], observed, removal=removal, k=k
                                ),
                            }
                        )
    result.update(
        conditions=summaries,
        paired_contrasts=contrasts,
        metric_rows=sum(len(r["evaluation"]["metric_rows"]) for r in available),
        interpretation=(
            "descriptive conditional val comparisons; no population inference or pooled seeds"
        ),
    )
    return result


def main():
    """Run bounded increments with atomic per-case saves; IG is always reused unchanged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--max-new-cases", type=int, default=1080)
    args = parser.parse_args()
    if args.max_new_cases < 0:
        parser.error("Nonnegative reference-case budget required")
    base, diagnostic, words, receipt_path = source_inputs()
    expected = build_plan(diagnostic, words, receipt_path)
    if args.prepare:
        if PLAN_PATH.exists() and load(PLAN_PATH) != expected:
            raise ValueError("Different comparison plan already exists; preserve it")
        _write_json(PLAN_PATH, expected)
    plan = load(PLAN_PATH)
    if plan != expected:
        raise ValueError("Comparison method, sources, settings or runtime changed")
    directory = ROOT / "results/large/bilstm_method_comparison" / plan["plan_id"]
    directory.mkdir(parents=True, exist_ok=True)
    conditions = {c["id"]: c for c in plan["conditions"]}
    with (directory / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        head = directory / "latest.json"
        previous = load(head) if head.exists() else {"plan_id": plan["plan_id"], "files": {}}
        names = {f"case-{j['job_id']}.json" for j in plan["jobs"]}
        if previous["plan_id"] != plan["plan_id"]:
            raise ValueError("Comparison index identity differs")
        for name, info in previous["files"].items():
            if name not in names or fingerprint(directory / name) != info:
                raise ValueError("Saved comparison bytes changed")
        if any(p.name not in names for p in directory.glob("case-*.json")):
            raise ValueError("Unexpected comparison files")
        records, files = {}, {}
        for job in plan["jobs"]:
            path = directory / f"case-{job['job_id']}.json"
            if path.exists():
                record = load(path)
                validate_recorded(
                    record, job, conditions[job["condition_id"]], plan, words[job["source_slot"]]
                )
                records[job["job_id"]] = record
                files[path.name] = fingerprint(path)

        def publish():
            value = {**state(plan, records), "files": files}
            _write_json(head, value)
            return value

        if any(r["status"] == "error" for r in records.values()):
            raise RuntimeError("Saved reference error requires inspection before continuation")
        models, new = {}, 0
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        for job in plan["jobs"]:
            if job["job_id"] in records:
                continue
            condition = conditions[job["condition_id"]]
            source = words[job["source_slot"]]
            record = {
                "plan_id": plan["plan_id"],
                "job": job,
                "condition": condition,
                "context": shared_context(source["context"]),
            }
            if condition["method"] == "ig":
                record.update(
                    status="completed"
                    if source["numerical_status"] == "accepted"
                    else "unavailable",
                    evaluation=source["evaluation"],
                    ig_numerical_status=source["numerical_status"],
                    unavailable_reasons=source["unavailable_reasons"],
                    origin="imported",
                )
            elif args.run and new < args.max_new_cases:
                print(
                    json.dumps(
                        {
                            "event": "reference_started",
                            "condition": condition["id"],
                            "source_case_id": job["source_case_id"],
                        }
                    ),
                    flush=True,
                )
                spec = base["models"][source["job"]["model_index"]]
                checkpoint = ROOT / base["restored_root"] / spec["checkpoint"]
                if fingerprint(checkpoint) != spec["checkpoint_fingerprint"]:
                    raise ValueError("Reference checkpoint bytes changed")
                if spec["run_id"] not in models:
                    models[spec["run_id"]] = BiLSTMPredictProba.load(
                        checkpoint, device=torch.device("cpu")
                    )
                item = base["cohorts"][spec["dataset"]]["examples"][source["job"]["example_index"]][
                    "input"
                ]
                item = tuple(item) if isinstance(item, list) else item
                try:
                    payload = evaluate_reference(
                        models[spec["run_id"]], item, source["context"], condition, SETTINGS
                    )
                    validate_payload(payload, source["context"], condition, SETTINGS)
                    record.update(status="completed", evaluation=payload, origin="measured")
                except Exception:
                    record.update(
                        status="error",
                        evaluation=None,
                        origin="measured",
                        error=traceback.format_exc(),
                    )
                new += 1
            else:
                continue
            validate_recorded(record, job, condition, plan, source)
            path = directory / f"case-{job['job_id']}.json"
            _write_json(path, record)
            records[job["job_id"]] = record
            files[path.name] = fingerprint(path)
            publish()
            if record["status"] == "error":
                raise RuntimeError("Reference error saved; inspect before continuing")
            if condition["method"] != "ig":
                print(
                    json.dumps(
                        {
                            "event": "reference_saved",
                            "condition": condition["id"],
                            "saved_jobs": len(records),
                            "planned_jobs": 1170,
                        }
                    ),
                    flush=True,
                )
        final = publish()
        report = summarize(plan, records)
        report["inputs"] = {"plan": fingerprint(PLAN_PATH), "index": fingerprint(head)}
        _write_json(ROOT / "results/bilstm_method_comparison_analysis.json", report)
        print(json.dumps({k: v for k, v in final.items() if k != "files"}))


if __name__ == "__main__":
    main()
