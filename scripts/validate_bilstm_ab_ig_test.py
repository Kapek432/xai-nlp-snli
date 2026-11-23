"""Qualify adaptive IG for A/B on a frozen subset of the shared NLI test pairs."""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from common.config import load_config
from common.runs import _write_json
from data_io.explain_subsets import load_explain_subsets
from eval.ig_diagnostic_runner import run_queue
from eval.ig_refinement_audit import audit_refinement
from neural.bilstm import BiLSTMPredictProba
from neural.bilstm_ig_validation import digest, fingerprint, select_cohort
from scripts.pilot_bilstm_ig_refinement import measure
from scripts.run_bilstm_ig_diagnostics import METHOD_KEYS, context_for
from scripts.validate_bilstm_ig_expansion import (
    BASE_PATH,
    DATASETS,
    REFERENCE_PATH,
    SOURCES,
    load_plan,
)

OUT = ROOT / "results/large/bilstm_ab_ig_test"
COUNT = 8


def load_model(base: dict, model_index: int) -> BiLSTMPredictProba:
    """Load the exact checkpoint bound into the test plan."""
    spec = base["models"][model_index]
    checkpoint = ROOT / base["restored_root"] / spec["checkpoint"]
    if fingerprint(checkpoint) != spec["checkpoint_fingerprint"]:
        raise ValueError("Checkpoint differs from the training plan")
    model = BiLSTMPredictProba.load(checkpoint, device=torch.device("cpu"))
    if (
        model.run_id != spec["run_id"]
        or model.dataset_id != spec["dataset"]
        or model.model.architecture != spec["variant"].split("--")[2]
    ):
        raise ValueError("Checkpoint metadata differs from the training plan")
    return model


def prepare(dataset: str) -> dict:
    """Freeze length ranks from the common test cohort before measuring IG."""
    base = json.loads(BASE_PATH.read_text())
    reference = json.loads(REFERENCE_PATH.read_text())
    directory = Path(load_config()["paths"]["data_processed"]) / "xai/full_v1" / dataset
    _, shared, _ = load_explain_subsets(directory)
    if len(shared) != 250:
        raise ValueError("Expected the shared cohort of 250 test pairs")
    examples = select_cohort(shared, dataset, count=COUNT)
    for case in examples:
        case["example_id"] = str(shared.iloc[case["source_position"]].example_id)
    models = [
        next(
            spec
            for spec in base["models"]
            if spec["variant"] == f"{dataset}--bilstm--{architecture}--fasttext"
            and spec["seed"] == 42
        )
        for architecture in ("a", "b")
    ]
    cohort = {"fingerprint": fingerprint(directory / "manifest.json"), "examples": examples}
    frozen = {
        "restored_root": base["restored_root"],
        "models": models,
        "cohorts": {dataset: cohort},
    }
    jobs, contexts = [], {}
    for model_index, spec in enumerate(models):
        model = load_model(frozen, model_index)
        for example_index, case in enumerate(examples):
            job_id = digest({"run_id": spec["run_id"], "example_id": case["example_id"]})
            job = {
                "job_id": job_id,
                "model_index": model_index,
                "example_index": example_index,
                "baseline": "pad",
            }
            jobs.append(job)
            batch = model.encode_for_attribution([tuple(case["input"])])
            actual, _ = model.attribution_embeddings(batch)
            with torch.no_grad():
                target = int(model.attribution_logits(actual, batch)[0].argmax())
            contexts[job_id] = {
                **context_for(frozen, job, target, batch.input_ids.shape[1]),
                "source_split": "test",
            }
    jobs.sort(key=lambda job: (job["example_index"], job["model_index"]))
    sources = [
        BASE_PATH,
        REFERENCE_PATH,
        Path(__file__).resolve(),
        directory / "manifest.json",
        directory / "test_explain_slow.parquet",
        *(ROOT / name for name in SOURCES),
    ]
    return {
        **{key: reference[key] for key in METHOD_KEYS},
        "protocol_id": "bilstm_ab_fasttext_ig_test_pilot_v1",
        "reference_campaign_id": reference["campaign_id"],
        "base": frozen,
        "jobs": jobs,
        "contexts": contexts,
        "sources": {str(path.relative_to(ROOT)): fingerprint(path) for path in sources},
    }


def worker(plan: dict, slot: int, destination: Path) -> None:
    """Measure one frozen test pair under the established numeric gates."""
    job = plan["jobs"][slot]
    context = plan["contexts"][job["job_id"]]
    base = plan["base"]
    model = load_model(base, job["model_index"])
    example = base["cohorts"][context["dataset"]]["examples"][job["example_index"]]
    result = measure(model, tuple(example["input"]), plan, {})
    _write_json(
        destination,
        {
            **result,
            "source_split": "test",
            "cohort_row_position": example["source_position"],
        },
    )


def audit(plan: dict, record: dict):
    """Check the test metadata, then reuse the original numerical auditor."""
    context = plan["contexts"][record["job"]["job_id"]]
    if record["status"] != "completed":
        return audit_refinement(record, plan, context)
    result = record["result"]
    if (
        result["source_split"] != "test"
        or result["cohort_row_position"] != context["source_position"]
    ):
        raise ValueError("Worker output does not match the frozen test row")
    # The original auditor uses val-specific field names. Only the audit view is translated.
    return audit_refinement(
        {
            **record,
            "result": {
                **result,
                "source_split": "val",
                "validation_row_position": result["cohort_row_position"],
            },
        },
        plan,
        context,
    )


def main() -> None:
    """Run, resume or audit the test pilot for one dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--run", action="store_true")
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
    if args.dataset is None:
        parser.error("Specify --dataset")
    directory = OUT / args.dataset
    path = directory / "plan.json"
    if args.run and not path.exists():
        plan = prepare(args.dataset)
        directory.mkdir(parents=True, exist_ok=True)
        _write_json(path, {**plan, "campaign_id": digest(plan)})
    plan = load_plan(path)
    result = run_queue(
        plan,
        directory,
        Path(__file__).resolve(),
        ROOT,
        partial(audit, plan),
        max_new_cases=len(plan["jobs"]),
        status_only=not args.run,
    )
    print(json.dumps(result["by_variant_seed"]), flush=True)


if __name__ == "__main__":
    main()
