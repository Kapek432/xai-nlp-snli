"""Resume adaptive IG on 250 shared NLI pairs and report matched word faithfulness."""

from __future__ import annotations

import argparse
import json
import math
import sys
from functools import partial
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from common.config import load_config
from common.interface import Explanation
from common.perturbations import input_words
from common.runs import _write_json
from common.words import aggregate_token_scores
from data_io.explain_subsets import load_explain_subsets
from eval.faithfulness import evaluate_faithfulness
from eval.ig_diagnostic_runner import run_queue, validate_record
from neural.bilstm_ig_validation import digest, fingerprint
from neural.tokenizer import tokenize
from scripts.analyze_bilstm_ig_diagnostics import read_indexed_records
from scripts.evaluate_bilstm_ig_words import SETTINGS
from scripts.run_bilstm_ig_diagnostics import METHOD_KEYS, context_for
from scripts.validate_bilstm_ab_ig_test import OUT as PILOT_OUT
from scripts.validate_bilstm_ab_ig_test import audit, load_model, worker
from scripts.validate_bilstm_ig_expansion import DATASETS, load_plan

OUT = ROOT / "results/large/bilstm_ab_ig_full"
METRICS = ("comprehensiveness", "sufficiency")


def pilot_snapshot(dataset):
    """Read and audit the immutable pilot records before reusing any scores."""
    directory = PILOT_OUT / dataset
    plan = load_plan(directory / "plan.json")
    index, records, identity = read_indexed_records(directory, plan, partial(audit, plan))
    if not index["all_cases_attempted"] or index["coverage"]["counts"]["accepted"] != len(
        plan["jobs"]
    ):
        raise ValueError("Expected a fully accepted pilot")
    return plan, index, records, identity


def prepare(dataset, pilot, index_identity):
    """Freeze the entire shared cohort; preserve its original row positions and IDs."""
    directory = Path(load_config()["paths"]["data_processed"]) / "xai/full_v1" / dataset
    _, shared, _ = load_explain_subsets(directory)
    examples = []
    for position, row in enumerate(shared.itertuples(index=False)):
        item = [str(row.premise), str(row.hypothesis)]
        examples.append(
            {
                "source_position": position,
                "example_id": str(row.example_id),
                "input": item,
                "raw_token_count": 1 + sum(len(tokenize(segment)) for segment in item),
            }
        )
    if len(examples) != 250 or len({case["example_id"] for case in examples}) != 250:
        raise ValueError("Expected 250 distinct shared test IDs")
    base = {
        **pilot["base"],
        "cohorts": {
            dataset: {
                "fingerprint": fingerprint(directory / "manifest.json"),
                "examples": examples,
            }
        },
    }
    jobs, contexts = [], {}
    for model_index, spec in enumerate(base["models"]):
        model = load_model(base, model_index)
        for position, case in enumerate(examples):
            job_id = digest({"run_id": spec["run_id"], "example_id": case["example_id"]})
            job = {
                "job_id": job_id,
                "model_index": model_index,
                "example_index": position,
                "baseline": "pad",
            }
            batch = model.encode_for_attribution([tuple(case["input"])])
            with torch.no_grad():
                actual, _ = model.attribution_embeddings(batch)
                target = int(model.attribution_logits(actual, batch)[0].argmax())
            jobs.append(job)
            contexts[job_id] = {
                **context_for(base, job, target, batch.input_ids.shape[1]),
                "source_split": "test",
            }
    jobs.sort(key=lambda job: (job["example_index"], job["model_index"]))
    plan = {
        **{key: pilot[key] for key in METHOD_KEYS},
        "protocol_id": "bilstm_ab_fasttext_ig_test_full_v1",
        "base": base,
        "jobs": jobs,
        "contexts": contexts,
        "pilot_campaign_id": pilot["campaign_id"],
        "pilot_index": index_identity,
        "sources": {
            **pilot["sources"],
            str(Path(__file__).resolve().relative_to(ROOT)): fingerprint(Path(__file__).resolve()),
        },
    }
    return {**plan, "campaign_id": digest(plan)}


def reuse(plan, pilot, index, records, index_identity):
    """Copy only audited records with identical context and numerical settings."""
    if (
        plan["pilot_campaign_id"] != pilot["campaign_id"]
        or plan["pilot_index"] != index_identity
        or any(plan[key] != pilot[key] for key in METHOD_KEYS)
    ):
        raise ValueError("Pilot or numerical settings differ from the frozen plan")
    slots = {job["job_id"]: slot for slot, job in enumerate(plan["jobs"])}
    imports = {}
    for old_slot, record in records.items():
        slot = slots[record["job"]["job_id"]]
        if record["context"] != plan["contexts"][record["job"]["job_id"]]:
            raise ValueError("Pilot input, target or model differs from the full cohort")
        imports[slot] = {
            **{key: value for key, value in record.items() if key != "outcome"},
            "job": plan["jobs"][slot],
            "campaign_id": plan["campaign_id"],
            "origin": "imported",
            "imported_from": {
                "campaign_id": pilot["campaign_id"],
                "slot": old_slot,
                "fingerprint": index["files"][f"case-{old_slot}.json"],
            },
        }
    return imports


def project(model, item, context, scores):
    """Project accepted scores onto exact word occurrences without dropping mass."""
    if (
        digest(list(item)) != context["input_digest"]
        or model.run_id != context["run_id"]
        or model.dataset_id != context["dataset"]
        or next(model.model.parameters()).dtype != torch.float32
        or context["baseline"] != "pad"
        or context["score"] != "logit"
        or context["score_layout"] != "encoded_token_positions"
    ):
        raise ValueError("Input, model or score layout differs")
    batch = model.encode_for_attribution([item])
    tokens = batch.token_words[0]
    special = batch.special_mask[0].tolist()
    if len(scores) != len(tokens) or len(scores) != context["retained_token_count"]:
        raise ValueError("Score layout differs from the original encoding")
    if any(abs(score) > 1e-12 for score, flag in zip(scores, special, strict=True) if flag):
        raise ValueError("Nonzero structural attribution cannot be dropped")
    words = aggregate_token_scores(
        input_words(item),
        list(scores),
        offsets=[(word.start, word.end) if word else (0, 0) for word in tokens],
        segments=[word.segment if word else None for word in tokens],
        special_mask=special,
        aggregation="sum",
        projection="strict",
    )
    if not math.isclose(
        sum(scores), sum(word.importance for word in words), abs_tol=1e-10, rel_tol=0
    ):
        raise ValueError("Projection did not preserve attribution mass")
    return Explanation(
        words,
        "ig",
        context["variant"],
        context["dataset"],
        predicted_label=context["target"],
        metadata={"model_run_id": model.run_id, "target_index": context["target"]},
    )


def metrics_report(plan, directory, dataset):
    """Compute metrics on accepted pairs only and retain the full coverage denominator."""
    audit_case = partial(audit, plan)
    index, records, identity = read_indexed_records(directory, plan, audit_case)
    if not index["all_cases_attempted"]:
        raise ValueError("Metrics require an outcome for every planned case")
    models = [load_model(plan["base"], i) for i in range(len(plan["base"]["models"]))]
    examples = plan["base"]["cohorts"][dataset]["examples"]
    accepted = {}
    for slot, record in records.items():
        outcome, _ = validate_record(record, plan, slot, audit_case)
        if outcome.status == "accepted":
            job = record["job"]
            accepted.setdefault(job["example_index"], {})[job["model_index"]] = (record, outcome)
    settings = {**SETTINGS, "split": "test"}
    rows = []
    for position, members in sorted(accepted.items()):
        if set(members) != {0, 1}:
            continue
        example = examples[position]
        item = tuple(example["input"])
        for model_index, (record, outcome) in sorted(members.items()):
            model = models[model_index]
            context = record["context"]
            explanation = project(model, item, context, outcome.scores)
            for removal in settings["removals"]:
                values = evaluate_faithfulness(
                    model,
                    [item],
                    [explanation],
                    k_percents=[0, *settings["k_percents"], 100],
                    removal=removal,
                    mask_token=settings["mask_token"] if removal == "mask" else None,
                    ranking=settings["ranking"],
                    batch_size=settings["batch_size"],
                )
                zero, full = values[0], values[-1]
                if (
                    zero["comprehensiveness"] != 0
                    or full["sufficiency"] != 0
                    or not math.isclose(
                        zero["sufficiency"], full["comprehensiveness"], rel_tol=0, abs_tol=1e-7
                    )
                    or zero["predicted_label"] != context["target"]
                ):
                    raise ValueError("Faithfulness endpoint or original prediction differs")
                for value in values[1:-1]:
                    rows.append(
                        {
                            **value,
                            "example_id": example["example_id"],
                            "source_position": example["source_position"],
                            "case_id": outcome.case_id,
                            "architecture": model.model.architecture,
                        }
                    )
    by_pair = {}
    for row in rows:
        key = (row["removal"], row["k_percent"], row["example_id"])
        by_pair.setdefault(key, {})[row["architecture"]] = row
    summary = []
    for removal in settings["removals"]:
        for k in settings["k_percents"]:
            pairs = [pair for key, pair in by_pair.items() if key[:2] == (removal, k)]
            for same_target_only in (False, True):
                selected = [
                    p
                    for p in pairs
                    if not same_target_only or p["a"]["target_index"] == p["b"]["target_index"]
                ]
                for metric in METRICS:
                    summary.append(
                        {
                            "removal": removal,
                            "k_percent": k,
                            "metric": metric,
                            "same_target_only": same_target_only,
                            "n": len(selected),
                            **(
                                {
                                    "a": fmean(p["a"][metric] for p in selected),
                                    "b": fmean(p["b"][metric] for p in selected),
                                    "b_minus_a": fmean(
                                        p["b"][metric] - p["a"][metric] for p in selected
                                    ),
                                }
                                if selected
                                else {"a": None, "b": None, "b_minus_a": None}
                            ),
                        }
                    )
    return {
        "dataset": dataset,
        "campaign_id": plan["campaign_id"],
        "settings": settings,
        "index": identity,
        "coverage": index["coverage"],
        "by_variant_seed": index["by_variant_seed"],
        "planned_pairs": len(examples),
        "paired_accepted": sum(len(m) == 2 for m in accepted.values()),
        "summary": summary,
        "rows": rows,
    }


def main():
    """Prepare and resume the full queue, or evaluate a completed snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--metrics", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Use the completed pilot for metrics")
    parser.add_argument("--max-new-cases", type=int, default=1)
    parser.add_argument("--worker-slot", type=int)
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.worker_slot is not None:
        if args.worker_output is None:
            parser.error("Worker requires an output path")
        worker(
            load_plan(args.worker_output.parent.parent / "plan.json"),
            args.worker_slot,
            args.worker_output,
        )
        return
    if args.dataset is None or args.max_new_cases < 0 or (args.pilot and not args.metrics):
        parser.error(
            "Specify --dataset; --pilot requires --metrics; case limit must be nonnegative"
        )
    directory = (PILOT_OUT if args.pilot else OUT) / args.dataset
    path = directory / "plan.json"
    if args.metrics:
        report = metrics_report(load_plan(path), directory, args.dataset)
        _write_json(directory / "faithfulness.json", report)
        print(json.dumps({key: report[key] for key in ("paired_accepted", "planned_pairs")}))
        return
    imports = None
    if args.run:
        pilot, index, records, identity = pilot_snapshot(args.dataset)
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            _write_json(path, prepare(args.dataset, pilot, identity))
        plan = load_plan(path)
        imports = reuse(plan, pilot, index, records, identity)
    else:
        plan = load_plan(path)
    result = run_queue(
        plan,
        directory,
        Path(__file__).resolve(),
        ROOT,
        partial(audit, plan),
        imports=imports,
        max_new_cases=args.max_new_cases,
        status_only=not args.run,
    )
    print(json.dumps(result["coverage"]), flush=True)


if __name__ == "__main__":
    main()
