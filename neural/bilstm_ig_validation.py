"""Frozen validation-only length cohorts and bounded BiLSTM IG experiment plans."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from common.runs import fingerprint_files
from common.tasks import get_dataset
from neural.bilstm_bundle import verify_input
from neural.tokenizer import tokenize

PROTOCOL = {
    "id": "bilstm_ig_validation_v1",
    "split": "val",
    "device": "cpu",
    "dtype": "float64",
    "seeds": [42, 43, 44],
    "baselines": ["pad", "unk"],
    "score": "logit",
    "target": "fixed_original_predicted_class",
    "local_completeness_control": True,
    "quadrature": [{"tolerance": 1e-4, "panels": 16}, {"tolerance": 1e-5, "panels": 32}],
    "max_gradient_evaluations_per_quadrature": 2048,
    "case_timeout_seconds": 180,
    "criteria": {
        "absolute_logit_completeness": 0.01,
        "token_stability": 0.001,
        "float32_float64_original_logit": 1e-4,
        "finite_difference_relative": 0.001,
        "both_quadratures_must_converge": True,
    },
    "sampling": "six unique nonempty inputs at equally spaced BiLSTM token-length ranks",
    "sampling_count_per_dataset": 6,
    "interpretation": "purposive stress cohort; no population failure-rate or significance claims",
    "selection_policy": "validation only; no automatic protocol adoption or test-based selection",
}


def fingerprint(path):
    """Fingerprint one local input with the shared streaming implementation."""
    return fingerprint_files([path], path.parent)[path.name]


def digest(value):
    """Return a canonical content identity, independent of JSON formatting."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def select_cohort(frame, dataset, count=6):
    """Select unique text inputs by length ranks; never consult the label column."""
    if type(count) is not int or count < 2:
        raise ValueError("Cohort count must be an integer >= 2")
    pair = get_dataset(dataset).task_type == "nli"
    unique = {}
    for position, row in enumerate(frame.itertuples(index=False)):
        item = [str(row.premise), str(row.hypothesis)] if pair else str(row.text)
        lengths = [len(tokenize(s)) for s in item] if pair else [len(tokenize(item))]
        if not sum(lengths):
            continue
        identity = digest({"dataset": dataset, "input": item})
        unique.setdefault(
            identity,
            {
                "example_id": identity,
                "source_position": position,
                "input": item,
                "raw_token_count": sum(lengths) + int(pair),
            },
        )
    order = sorted(unique.values(), key=lambda r: (r["raw_token_count"], r["example_id"]))
    if len(order) < count:
        raise ValueError("Too few unique nonempty validation inputs")
    ranks = [i * (len(order) - 1) // (count - 1) for i in range(count)]
    return [
        {
            **order[rank],
            "length_rank": rank,
            "pool_size": len(order),
            "rank_fraction": rank / (len(order) - 1),
        }
        for rank in ranks
    ]


def build_plan(project):
    """Bind 45 final checkpoints, validation bytes, sources and 540 paired cases."""
    receipt = json.loads((project / "results/bilstm_training_import_verification.json").read_text())
    if not receipt["complete"]:
        raise ValueError("Training receipt is incomplete")
    restored = Path(receipt["restored_root"])
    bundle = verify_input(restored)
    if bundle["bundle_id"] != receipt["bundle_id"]:
        raise ValueError("Input bundle differs from training receipt")
    cohorts = {}
    for dataset in ("sst2", "snli", "polemo2", "cdsc_e"):
        relative = f"data/processed/{dataset}/val.parquet"
        path = restored / relative
        cohorts[dataset] = {
            "path": relative,
            "fingerprint": fingerprint(path),
            "examples": select_cohort(pd.read_parquet(path), dataset),
        }
    models = []
    for path in (restored / "results/experiments").glob("*/runs/*/result.json"):
        record = json.loads(path.read_text())
        if record["stage"] != "final":
            continue
        checkpoint = restored / record["checkpoint"]
        manifest = json.loads((path.parent / "manifest.json").read_text())
        expected = manifest["outputs"]["model.pt"]
        if fingerprint(checkpoint) != expected:
            raise ValueError("Checkpoint differs from completed history")
        models.append(
            {
                "variant": record["experiment"]["variant_id"],
                "dataset": record["experiment"]["variant"]["dataset_id"],
                "seed": record["experiment"]["training_seed"],
                "run_id": record["run_id"],
                "checkpoint": record["checkpoint"],
                "checkpoint_fingerprint": expected,
                "max_len": record["hparams"]["max_len"],
            }
        )
    groups = {}
    for model in models:
        groups.setdefault(model["variant"], []).append(model["seed"])
    if len(groups) != 15 or any(sorted(s) != [42, 43, 44] for s in groups.values()):
        raise ValueError("Require 15 variants and all three distinct final seeds")
    sources = [
        path
        for directory in ("common", "neural", "explain")
        for path in (project / directory).glob("*.py")
    ]
    sources += [
        project / f"scripts/{name}.py"
        for name in (
            "prepare_bilstm_ig_validation",
            "run_bilstm_ig_validation",
            "diagnose_bilstm_ig_path",
            "compare_bilstm_training",
        )
    ]
    core = {
        "schema_version": 1,
        "bundle_id": bundle["bundle_id"],
        "protocol": PROTOCOL,
        "restored_root": restored.relative_to(project).as_posix(),
        "cohorts": cohorts,
        "models": sorted(models, key=lambda m: (m["variant"], m["seed"])),
        "sources": {p.relative_to(project).as_posix(): fingerprint(p) for p in sorted(sources)},
    }
    plan_id = digest(core)
    jobs = []
    for model_index, model in enumerate(core["models"]):
        for example_index, example in enumerate(cohorts[model["dataset"]]["examples"]):
            for baseline in PROTOCOL["baselines"]:
                job = {
                    "model_index": model_index,
                    "example_index": example_index,
                    "baseline": baseline,
                }
                jobs.append({"job_id": digest({"plan_id": plan_id, **job}), **job})
    return {"plan_id": plan_id, **core, "jobs": jobs}


def verify_plan(plan, project):
    """Reject edited plans, source drift or altered validation data before execution."""
    core = {k: v for k, v in plan.items() if k not in {"plan_id", "jobs"}}
    if digest(core) != plan["plan_id"]:
        raise ValueError("Plan identity differs")
    expected_jobs = []
    for mi, model in enumerate(plan["models"]):
        for ei in range(len(plan["cohorts"][model["dataset"]]["examples"])):
            for baseline in plan["protocol"]["baselines"]:
                job = {"model_index": mi, "example_index": ei, "baseline": baseline}
                expected_jobs.append({"job_id": digest({"plan_id": plan["plan_id"], **job}), **job})
    if plan["jobs"] != expected_jobs:
        raise ValueError("Plan job inventory differs")
    for name, expected in plan["sources"].items():
        if fingerprint(project / name) != expected:
            raise ValueError(f"Plan source changed: {name}")
    for cohort in plan["cohorts"].values():
        if fingerprint(project / plan["restored_root"] / cohort["path"]) != cohort["fingerprint"]:
            raise ValueError("Validation data changed")
