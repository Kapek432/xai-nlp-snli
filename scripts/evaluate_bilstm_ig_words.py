"""Resumable val-only word projection and comp/suff for audited B IG cases."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from common.perturbations import top_k_indices
from common.runs import _write_json
from eval.bilstm_ig_words import evaluate_accepted_ig
from eval.ig_diagnostic_runner import validate_record
from eval.ig_refinement_audit import audit_refinement
from neural.bilstm import BiLSTMPredictProba
from neural.bilstm_ig_validation import digest, fingerprint, verify_plan
from neural.vocab import Vocab
from scripts.analyze_bilstm_ig_diagnostics import read_indexed_records
from scripts.run_bilstm_ig_diagnostics import (
    BUDGET_PATH,
    FIXED_PATH,
    GAUSS_PATH,
    REFINEMENT_PATH,
    load,
    references_for,
    verify,
    verify_budget,
    verify_fixed,
    verify_gauss,
    verify_refinement,
)
from scripts.run_bilstm_ig_diagnostics import (
    PLAN_PATH as DIAGNOSTIC_PATH,
)

PLAN_PATH = ROOT / "results/bilstm_ig_word_metrics_plan.json"
SETTINGS = {
    "k_percents": [1, 5, 10, 20, 50],
    "endpoint_controls": [0, 100],
    "removals": ["delete", "mask"],
    "mask_token": Vocab.UNK,
    "ranking": "signed",
    "aggregation": "sum",
    "batch_size": 32,
    "metric_prediction_dtype": "float32",
    "metric_score": "probability",
    "attribution_score": "logit",
    "split": "val",
}
SOURCES = (
    "eval/bilstm_ig_words.py",
    "scripts/evaluate_bilstm_ig_words.py",
    "eval/faithfulness.py",
    "explain/perturbation_context.py",
    "common/words.py",
    "common/perturbations.py",
    "scripts/analyze_bilstm_ig_diagnostics.py",
)


def verified_inputs():
    """Audit every diagnostic case and bind the completed campaign receipt."""
    base = load(ROOT / "results/bilstm_ig_validation_plan.json")
    budget, gauss, fixed, refinement = map(
        load, (BUDGET_PATH, GAUSS_PATH, FIXED_PATH, REFINEMENT_PATH)
    )
    verify_plan(base, ROOT)
    verify_budget(budget, base)
    verify_gauss(gauss, base, budget)
    verify_fixed(fixed, base, gauss)
    verify_refinement(refinement, fixed)
    diagnostic = load(DIAGNOSTIC_PATH)
    verify(diagnostic, base, fixed, refinement)
    references = references_for(budget)

    def audit(record):
        job_id = record["job"]["job_id"]
        r = references.get(job_id, {}).get("result", {})
        scores = r["runs"][-1]["token_attributions"] if r.get("diagnostic_passed") else None
        return audit_refinement(record, diagnostic, diagnostic["contexts"][job_id], scores)

    directory = ROOT / "results/large/bilstm_ig_diagnostics" / diagnostic["campaign_id"]
    index, records, info = read_indexed_records(directory, diagnostic, audit)
    proof_path = ROOT / "results/bilstm_ig_diagnostics_completion.json"
    proof = load(proof_path)
    if (
        not index["all_cases_attempted"]
        or not proof["complete"]
        or info != proof["final_index_fingerprint"]
        or fingerprint(DIAGNOSTIC_PATH) != proof["plan_fingerprint"]
    ):
        raise ValueError("Completed diagnostic receipt differs")
    return base, diagnostic, index, records, audit, proof_path


def metric_plan(diagnostic, index, proof_path):
    """Predeclare metric settings and immutable source bindings before prediction."""
    core = {
        "protocol_id": "bilstm_ig_word_faithfulness_val_v1",
        "diagnostic_campaign_id": diagnostic["campaign_id"],
        "jobs": diagnostic["jobs"],
        "settings": SETTINGS,
        "runtime": diagnostic["runtime"],
        "diagnostic_plan_fingerprint": fingerprint(DIAGNOSTIC_PATH),
        "completion_fingerprint": fingerprint(proof_path),
        "source_cases": index["files"],
        "sources": {name: fingerprint(ROOT / name) for name in SOURCES},
        "interpretation": "conditional diagnostic metrics on accepted purposive val inputs",
        "production_protocol_adopted": False,
    }
    return {"plan_id": digest(core), **core}


def validate_saved(record, *, plan, slot, source, outcome):
    """Reject changed context, unavailable metric substitutions and malformed probabilities."""
    if (
        record["plan_id"] != plan["plan_id"]
        or record["job"] != plan["jobs"][slot]
        or record["context"] != source["context"]
        or record["source_fingerprint"] != plan["source_cases"][f"case-{slot}.json"]
        or record["numerical_status"] != outcome.status
        or list(record["unavailable_reasons"]) != list(outcome.reasons)
    ):
        raise ValueError("Saved metric context differs")
    payload = record["evaluation"]
    if outcome.status != "accepted":
        if any(payload[k] is not None for k in ("explanation", "metric_rows", "endpoint_controls")):
            raise ValueError("Unavailable IG cannot contain word metrics")
        return
    rows = payload["metric_rows"]
    expected = {(r, float(k)) for r in SETTINGS["removals"] for k in SETTINGS["k_percents"]}
    if len(rows) != len(expected) or {(r["removal"], r["k_percent"]) for r in rows} != expected:
        raise ValueError("Metric condition inventory differs")
    exp = payload["explanation"]
    if (
        exp["metadata"]["model_run_id"] != source["context"]["run_id"]
        or exp["metadata"]["target_index"] != source["context"]["target"]
    ):
        raise ValueError("Word explanation target or run differs")
    if not math.isclose(
        sum(a["importance"] for a in exp["attributions"]),
        sum(outcome.scores),
        rel_tol=0,
        abs_tol=1e-10,
    ):
        raise ValueError("Word explanation mass differs")
    for r in rows:
        if (
            r["target_index"] != source["context"]["target"]
            or r["model_run_id"] != source["context"]["run_id"]
            or r["ranking"] != SETTINGS["ranking"]
            or r["mask_token"] != (SETTINGS["mask_token"] if r["removal"] == "mask" else None)
        ):
            raise ValueError("Metric target, run or perturbation context differs")
        selected = top_k_indices(
            [a["importance"] for a in exp["attributions"]],
            r["k_percent"],
            ranking=SETTINGS["ranking"],
        )
        if (
            r["visible_n"] != len(exp["attributions"])
            or r["selected_indices"] != selected
            or r["selected_n"] != len(selected)
        ):
            raise ValueError("Metric occurrence selection differs")
        for metric, probability in (
            ("comprehensiveness", "removed_target_probability"),
            ("sufficiency", "retained_target_probability"),
        ):
            original, perturbed = r["original_target_probability"], r[probability]
            if (
                not all(math.isfinite(v) for v in (original, perturbed, r[metric]))
                or not 0 <= original <= 1
                or not 0 <= perturbed <= 1
                or not math.isclose(original - perturbed, r[metric], rel_tol=0, abs_tol=1e-12)
            ):
                raise ValueError("Metric probability drop differs")
    controls = payload["endpoint_controls"]
    if (
        len(controls) != 2
        or {c["removal"] for c in controls} != set(SETTINGS["removals"])
        or any(c["comp_at_zero"] != 0 or c["suff_at_hundred"] != 0 for c in controls)
    ):
        raise ValueError("Metric endpoint controls differ")


def summarize(plan, diagnostic, source_index, saved):
    """Report means only within variant/seed/removal/k, with all planned denominators."""
    groups = {}
    for job in plan["jobs"]:
        ctx = diagnostic["contexts"][job["job_id"]]
        groups.setdefault((ctx["variant"], ctx["seed"]), []).append(job["job_id"])
    summaries = []
    for (variant, seed), ids in sorted(groups.items()):
        cases = [r for r in saved.values() if r["job"]["job_id"] in ids]
        eligible = [r for r in cases if r["numerical_status"] == "accepted"]
        for removal in SETTINGS["removals"]:
            for k in SETTINGS["k_percents"]:
                rows = [
                    q
                    for r in eligible
                    for q in r["evaluation"]["metric_rows"]
                    if q["removal"] == removal and q["k_percent"] == k
                ]
                summaries.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "removal": removal,
                        "k_percent": k,
                        "n_planned": len(ids),
                        "n_available": len(rows),
                        **{
                            f"mean_{m}": statistics.mean(r[m] for r in rows) if rows else None
                            for m in ("comprehensiveness", "sufficiency")
                        },
                    }
                )
    return {
        "plan_id": plan["plan_id"],
        "complete": len(saved) == len(plan["jobs"]),
        "planned_cases": len(plan["jobs"]),
        "saved_cases": len(saved),
        "metric_available_cases": sum(r["numerical_status"] == "accepted" for r in saved.values()),
        "metric_unavailable_cases": sum(
            r["numerical_status"] != "accepted" for r in saved.values()
        ),
        "pending_cases": len(plan["jobs"]) - len(saved),
        "metric_rows": sum(len(r["evaluation"]["metric_rows"] or []) for r in saved.values()),
        "diagnostic_coverage": source_index["coverage"],
        "conditions": summaries,
        "interpretation": (
            "conditional on accepted cases in purposive val cohort; no test claims or CIs"
        ),
        "production_protocol_adopted": False,
    }


def main():
    """Compute probability perturbations from saved IG, never recompute attributions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--max-new-cases", type=int, default=90)
    args = parser.parse_args()
    if args.max_new_cases < 0:
        parser.error("Nonnegative case budget required")
    base, diagnostic, index, sources, audit, proof_path = verified_inputs()
    expected = metric_plan(diagnostic, index, proof_path)
    if args.prepare:
        if PLAN_PATH.exists() and load(PLAN_PATH) != expected:
            raise ValueError("Different metric plan exists; preserve it")
        _write_json(PLAN_PATH, expected)
    plan = load(PLAN_PATH)
    if plan != expected:
        raise ValueError("Metric source, settings or runtime changed")
    directory = ROOT / "results/large/bilstm_ig_words" / plan["plan_id"]
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        head = directory / "latest.json"
        if head.exists():
            previous = load(head)
            if previous["plan_id"] != plan["plan_id"]:
                raise ValueError("Metric index plan differs")
            for name, info in previous["files"].items():
                if (
                    name not in {f"case-{i}.json" for i in range(90)}
                    or fingerprint(directory / name) != info
                ):
                    raise ValueError("Saved metric case changed")
        if any(
            p.name not in {f"case-{i}.json" for i in range(90)}
            for p in directory.glob("case-*.json")
        ):
            raise ValueError("Unplanned word metric case")
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        models, saved, new = {}, {}, 0
        # Validate the entire saved inventory before replacing its index on resume.
        for slot, source in sources.items():
            path = directory / f"case-{slot}.json"
            if path.exists():
                outcome, _ = validate_record(source, diagnostic, slot, audit)
                record = load(path)
                validate_saved(record, plan=plan, slot=slot, source=source, outcome=outcome)
                saved[slot] = record
        for slot, job in enumerate(plan["jobs"]):
            if slot in saved:
                continue
            source = sources[slot]
            outcome, _ = validate_record(source, diagnostic, slot, audit)
            path = directory / f"case-{slot}.json"
            if args.run and new < args.max_new_cases:
                spec = base["models"][job["model_index"]]
                example = base["cohorts"][spec["dataset"]]["examples"][job["example_index"]]
                item = (
                    tuple(example["input"])
                    if isinstance(example["input"], list)
                    else example["input"]
                )
                model = None
                if outcome.status == "accepted":
                    checkpoint = ROOT / base["restored_root"] / spec["checkpoint"]
                    if fingerprint(checkpoint) != spec["checkpoint_fingerprint"]:
                        raise ValueError("Metric checkpoint changed")
                    if spec["run_id"] not in models:
                        models[spec["run_id"]] = BiLSTMPredictProba.load(
                            checkpoint, device=torch.device("cpu")
                        )
                    model = models[spec["run_id"]]
                payload = evaluate_accepted_ig(
                    model,
                    item,
                    outcome,
                    context=source["context"],
                    case_id=job["job_id"],
                    protocol_id=diagnostic["campaign_id"],
                    settings=SETTINGS,
                )
                record = {
                    "plan_id": plan["plan_id"],
                    "job": job,
                    "context": source["context"],
                    "source_fingerprint": index["files"][f"case-{slot}.json"],
                    "numerical_status": outcome.status,
                    "unavailable_reasons": outcome.reasons,
                    "evaluation": payload,
                }
                validate_saved(record, plan=plan, slot=slot, source=source, outcome=outcome)
                _write_json(path, record)
                new += 1
                print(json.dumps({"saved_slot": slot, "status": outcome.status}), flush=True)
            else:
                continue
            validate_saved(record, plan=plan, slot=slot, source=source, outcome=outcome)
            saved[slot] = record
            value = summarize(plan, diagnostic, index, saved)
            value["files"] = {
                f"case-{i}.json": fingerprint(directory / f"case-{i}.json") for i in saved
            }
            _write_json(head, value)
        report = summarize(plan, diagnostic, index, saved)
        if saved:
            final_index = {
                **report,
                "files": {
                    f"case-{i}.json": fingerprint(directory / f"case-{i}.json") for i in saved
                },
            }
            _write_json(head, final_index)
        report["inputs"] = (
            {"plan": fingerprint(PLAN_PATH), "index": fingerprint(head)} if saved else {}
        )
        _write_json(ROOT / "results/bilstm_ig_word_metrics_summary.json", report)
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in (
                        "plan_id",
                        "complete",
                        "saved_cases",
                        "metric_available_cases",
                        "metric_unavailable_cases",
                        "metric_rows",
                    )
                }
            )
        )


if __name__ == "__main__":
    main()
