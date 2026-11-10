"""Run the frozen bounded BiLSTM IG diagnostic on fresh validation pairs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch

from common.runs import _write_json
from eval.ig_diagnostic_runner import run_queue
from eval.ig_refinement_audit import audit_refinement
from neural.bilstm import BiLSTMPredictProba
from neural.bilstm_ig_validation import digest, fingerprint, select_cohort
from scripts.run_bilstm_ig_diagnostics import METHOD_KEYS, context_for, worker
from scripts.run_bilstm_ig_validation import runtime

BASE_PATH = ROOT / "results/bilstm_ig_validation_plan.json"
REFERENCE_PATH = ROOT / "results/bilstm_ig_diagnostics_plan.json"
OUT = ROOT / "results/large/bilstm_ig_expansion"
DATASETS = ("snli", "cdsc_e")
COUNT = 12
SOURCES = (
    "scripts/validate_bilstm_ig_expansion.py",
    "scripts/run_bilstm_ig_diagnostics.py",
    "scripts/pilot_bilstm_ig_refinement.py",
    "scripts/pilot_bilstm_ig_gauss.py",
    "eval/ig_diagnostic_runner.py",
    "eval/ig_refinement_audit.py",
    "eval/ig_outcomes.py",
    "explain/gauss_refinement_diagnostic.py",
    "neural/bilstm.py",
    "neural/bilstm_ig_validation.py",
)


def prepare(dataset: str) -> dict:
    """Freeze a disjoint, length-spread cohort with original FP32 target identities."""
    base = json.loads(BASE_PATH.read_text())
    reference = json.loads(REFERENCE_PATH.read_text())
    (spec,) = [
        entry
        for entry in base["models"]
        if entry["variant"] == f"{dataset}--bilstm--b--fasttext" and entry["seed"] == 42
    ]
    cohort = base["cohorts"][dataset]
    restored = ROOT / base["restored_root"]
    data = restored / cohort["path"]
    checkpoint = restored / spec["checkpoint"]
    if (
        fingerprint(data) != cohort["fingerprint"]
        or fingerprint(checkpoint) != spec["checkpoint_fingerprint"]
    ):
        raise ValueError("Validation split or checkpoint differs from the original plan")
    previous = {item["example_id"] for item in cohort["examples"]}
    candidates = [
        item
        for item in select_cohort(pd.read_parquet(data), dataset, count=COUNT + len(previous))
        if item["example_id"] not in previous
    ]
    examples = [candidates[i * (len(candidates) - 1) // (COUNT - 1)] for i in range(COUNT)]
    expanded = {
        "restored_root": base["restored_root"],
        "models": [spec],
        "cohorts": {dataset: {**cohort, "examples": examples}},
    }
    model = BiLSTMPredictProba.load(checkpoint, device=torch.device("cpu"))
    if model.run_id != spec["run_id"] or model.dataset_id != dataset:
        raise ValueError("Checkpoint metadata differs from the original plan")
    jobs, contexts = [], {}
    for index, example in enumerate(examples):
        job_id = digest({"variant": spec["variant"], "seed": 42, "example": example["example_id"]})
        job = {"job_id": job_id, "model_index": 0, "example_index": index, "baseline": "pad"}
        jobs.append(job)
        batch = model.encode_for_attribution([tuple(example["input"])])
        actual, _ = model.attribution_embeddings(batch)
        with torch.no_grad():
            target = int(model.attribution_logits(actual, batch)[0].argmax())
        contexts[job_id] = context_for(expanded, job, target, batch.input_ids.shape[1])
    return {
        **{key: reference[key] for key in METHOD_KEYS},
        "protocol_id": "bilstm_ig_b_fasttext_expansion_v1",
        "reference_campaign_id": reference["campaign_id"],
        "base": expanded,
        "jobs": jobs,
        "contexts": contexts,
        "sources": {
            str(path.relative_to(ROOT)): fingerprint(path)
            for path in (BASE_PATH, REFERENCE_PATH, *(ROOT / name for name in SOURCES))
        },
    }


def load_plan(path: Path) -> dict:
    """Check campaign identity, code and environment before executing or auditing."""
    plan = json.loads(path.read_text())
    if digest({k: v for k, v in plan.items() if k != "campaign_id"}) != plan["campaign_id"]:
        raise ValueError("Campaign identity differs")
    if plan["runtime"] != runtime() or plan["captum_version"] != importlib.metadata.version(
        "captum"
    ):
        raise ValueError("Diagnostic environment differs")
    if any(fingerprint(ROOT / name) != info for name, info in plan["sources"].items()):
        raise ValueError("Diagnostic source files differ")
    return plan


def audit(plan: dict, record: dict):
    """Replay the numerical acceptance gates for a saved result."""
    return audit_refinement(record, plan, plan["contexts"][record["job"]["job_id"]])


def main() -> None:
    """Run or resume the independent expansion for one dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--max-new-cases", type=int, default=COUNT)
    parser.add_argument("--worker-slot", type=int)
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    if args.worker_slot is not None:
        if args.worker_output is None:
            parser.error("Worker requires an output path")
        plan = load_plan(args.worker_output.parent.parent / "plan.json")
        worker(plan, plan["base"], {}, args.worker_slot, args.worker_output)
        return
    if args.dataset is None or args.max_new_cases < 0:
        parser.error("Specify a dataset and a nonnegative case budget")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    directory = OUT / args.dataset
    plan_path = directory / "plan.json"
    if args.run and not plan_path.exists():
        plan = prepare(args.dataset)
        directory.mkdir(parents=True, exist_ok=True)
        _write_json(plan_path, {**plan, "campaign_id": digest(plan)})
    plan = load_plan(plan_path)
    value = run_queue(
        plan,
        directory,
        Path(__file__).resolve(),
        ROOT,
        partial(audit, plan),
        max_new_cases=args.max_new_cases,
        status_only=not args.run,
    )
    print(json.dumps(value["coverage"]), flush=True)


if __name__ == "__main__":
    main()
