"""Bounded full-matrix B diagnostics with explicit numerical outcomes and resume."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from common.runs import _write_json
from eval.ig_diagnostic_runner import run_queue
from eval.ig_refinement_audit import audit_refinement
from neural.bilstm import BiLSTMPredictProba
from neural.bilstm_ig_validation import digest, fingerprint, verify_plan
from scripts.pilot_bilstm_ig_budget import PLAN_PATH as BUDGET_PATH
from scripts.pilot_bilstm_ig_budget import verify as verify_budget
from scripts.pilot_bilstm_ig_gauss import PLAN_PATH as GAUSS_PATH
from scripts.pilot_bilstm_ig_gauss import verify as verify_gauss
from scripts.pilot_bilstm_ig_refinement import PLAN_PATH as REFINEMENT_PATH
from scripts.pilot_bilstm_ig_refinement import measure
from scripts.pilot_bilstm_ig_refinement import verify as verify_refinement
from scripts.run_bilstm_ig_gauss_validation import PLAN_PATH as FIXED_PATH
from scripts.run_bilstm_ig_gauss_validation import verify as verify_fixed
from scripts.run_bilstm_ig_validation import runtime

PLAN_PATH = ROOT / "results/bilstm_ig_diagnostics_plan.json"
METHOD_KEYS = (
    "runtime",
    "captum_version",
    "baseline",
    "dtype",
    "case_timeout_seconds",
    "levels",
    "minimum_fine_steps",
    "acceptance_window",
    "stop_policy",
    "criteria",
    "captum_parity",
    "captum_reference_steps",
    "converged_simpson_reference_token_tolerance",
)
SOURCES = (
    "eval/ig_outcomes.py",
    "eval/ig_refinement_audit.py",
    "eval/ig_diagnostic_runner.py",
    "scripts/run_bilstm_ig_diagnostics.py",
)


def load(path):
    """Read immutable JSON inputs."""
    return json.loads(path.read_text())


def context_for(base, job, target, retained_token_count):
    """Bind raw-token diagnostic scores to a precise input, checkpoint and target."""
    spec = base["models"][job["model_index"]]
    cohort = base["cohorts"][spec["dataset"]]
    example = cohort["examples"][job["example_index"]]
    return {
        "dataset": spec["dataset"],
        "variant": spec["variant"],
        "seed": spec["seed"],
        "run_id": spec["run_id"],
        "checkpoint": spec["checkpoint_fingerprint"],
        "cohort": cohort["fingerprint"],
        "example_id": example["example_id"],
        "input_digest": digest(example["input"]),
        "source_position": example["source_position"],
        "raw_token_count": example["raw_token_count"],
        "retained_token_count": retained_token_count,
        "target": target,
        "source_split": "val",
        "baseline": "pad",
        "score": "logit",
        "target_policy": "fixed_original_predicted_class",
        "score_layout": "encoded_token_positions",
        "metric_scope": "raw_token_numerical_diagnostics_only",
    }


def selected_jobs(base, fixed, refinement):
    """Retain all 90 jobs, importing five first and ordering others by known length."""
    reused = refinement["jobs"]
    ids = {job["job_id"] for job in reused}
    remaining = [job for job in fixed["jobs"] if job["job_id"] not in ids]
    remaining.sort(
        key=lambda j: (
            base["cohorts"][base["models"][j["model_index"]]["dataset"]]["examples"][
                j["example_index"]
            ]["raw_token_count"],
            j["job_id"],
        )
    )
    jobs = reused + remaining
    if len(jobs) != 90 or len({j["job_id"] for j in jobs}) != 90 or len(reused) != 5:
        raise ValueError("Require 90 distinct B/PAD jobs and all five reusable outcomes")
    if any(j not in fixed["jobs"] for j in jobs):
        raise ValueError("Unplanned diagnostic job")
    return jobs


def prepare(base, fixed, refinement):
    """Freeze method equivalence, complete inventory, raw target identities and sources."""
    fixed_dir = ROOT / "results/large/bilstm_ig_gauss_B_validation" / fixed["pilot_id"]
    reused_dir = ROOT / "results/large/bilstm_ig_refinement_pilot" / refinement["pilot_id"]
    fixed_index = load(fixed_dir / "latest.json")
    reuse_index = load(reused_dir / "latest.json")
    if not fixed_index["all_cases_attempted"] or not reuse_index["all_cases_attempted"]:
        raise ValueError("Source diagnostics unfinished")
    contexts = {}
    for slot, job in enumerate(fixed["jobs"]):
        source = fixed_dir / f"case-{slot}.json"
        if fingerprint(source) != fixed_index["files"][source.name]:
            raise ValueError("Source case changed")
        result = load(source)["result"]
        contexts[job["job_id"]] = context_for(
            base, job, result["target"], len(result["runs"][-1]["token_attributions"])
        )
    core = {
        "protocol_id": "bilstm_ig_bounded_B_diagnostics_v1",
        "source_plan_id": base["plan_id"],
        "source_fixed_id": fixed["pilot_id"],
        "source_refinement_id": refinement["pilot_id"],
        **{key: refinement[key] for key in METHOD_KEYS},
        "jobs": selected_jobs(base, fixed, refinement),
        "contexts": contexts,
        "reuse_policy": "all five outcomes including failures and timeouts; no regrading",
        "ordering": "five imports first, remaining increasing raw token count then job ID",
        "protocol_adopted": False,
        "source_plans": {
            p.relative_to(ROOT).as_posix(): fingerprint(p) for p in (FIXED_PATH, REFINEMENT_PATH)
        },
        "source_indexes": {
            p.relative_to(ROOT).as_posix(): fingerprint(p)
            for p in (fixed_dir / "latest.json", reused_dir / "latest.json")
        },
        "reusable_files": {
            p.relative_to(ROOT).as_posix(): fingerprint(p)
            for p in sorted(reused_dir.glob("case-*.json"))
        },
        "source_files": {name: fingerprint(ROOT / name) for name in SOURCES},
    }
    plan = {"campaign_id": digest(core), **core}
    if PLAN_PATH.exists() and load(PLAN_PATH) != plan:
        raise ValueError("A different diagnostic plan already exists; preserve it")
    _write_json(PLAN_PATH, plan)
    return plan


def verify(plan, base, fixed, refinement):
    """Reject method, runtime, source and full input identity drift before work."""
    if digest({k: v for k, v in plan.items() if k != "campaign_id"}) != plan["campaign_id"]:
        raise ValueError("Diagnostic plan identity differs")
    if (
        plan["source_plan_id"] != base["plan_id"]
        or plan["source_fixed_id"] != fixed["pilot_id"]
        or plan["source_refinement_id"] != refinement["pilot_id"]
        or plan["jobs"] != selected_jobs(base, fixed, refinement)
    ):
        raise ValueError("Diagnostic matrix differs")
    if any(plan[k] != refinement[k] for k in METHOD_KEYS):
        raise ValueError("Diagnostic method differs from refinement pilot")
    if (
        runtime() != plan["runtime"]
        or importlib.metadata.version("captum") != plan["captum_version"]
    ):
        raise ValueError("Diagnostic runtime differs")
    for key in ("source_plans", "source_indexes", "reusable_files", "source_files"):
        for name, info in plan[key].items():
            if fingerprint(ROOT / name) != info:
                raise ValueError(f"Diagnostic source changed: {name}")
    fixed_dir = ROOT / "results/large/bilstm_ig_gauss_B_validation" / fixed["pilot_id"]
    index = load(fixed_dir / "latest.json")
    for slot, job in enumerate(fixed["jobs"]):
        path = fixed_dir / f"case-{slot}.json"
        if fingerprint(path) != index["files"][path.name]:
            raise ValueError("Original target source changed")
        result = load(path)["result"]
        if plan["contexts"][job["job_id"]] != context_for(
            base, job, result["target"], len(result["runs"][-1]["token_attributions"])
        ):
            raise ValueError("Diagnostic input context changed")


def references_for(budget):
    """Use only source-bound Simpson references, with their original pass flags."""
    directory = ROOT / "results/large/bilstm_ig_budget_pilot" / budget["pilot_id"]
    return {
        job["job_id"]: load(directory / f"case-{slot}.json")
        for slot, job in enumerate(budget["jobs"])
    }


def worker(plan, base, references, slot, output):
    """Measure one original input; enforce checkpoint and original FP32 target identity."""
    job = plan["jobs"][slot]
    spec = base["models"][job["model_index"]]
    example = base["cohorts"][spec["dataset"]]["examples"][job["example_index"]]
    checkpoint = ROOT / base["restored_root"] / spec["checkpoint"]
    if fingerprint(checkpoint) != spec["checkpoint_fingerprint"]:
        raise ValueError("Checkpoint changed")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = BiLSTMPredictProba.load(checkpoint, device=torch.device("cpu"))
    if model.run_id != spec["run_id"] or model.dataset_id != spec["dataset"]:
        raise ValueError("Checkpoint identity differs")
    item = example["input"]
    item = tuple(item) if isinstance(item, list) else item
    result = measure(model, item, plan, references.get(job["job_id"], {}))
    result["validation_row_position"] = example["source_position"]
    if result["target"] != plan["contexts"][job["job_id"]]["target"]:
        raise ValueError("Original predicted target differs")
    _write_json(output, result)


def main():
    """Prepare, inspect, or run at most one new case by default; never promote a protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--max-new-cases", type=int, default=1)
    parser.add_argument("--worker-slot", type=int)
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    if args.max_new_cases < 0 or (args.run and args.status):
        parser.error("Use a nonnegative case budget and either run or status")
    base = load(ROOT / "results/bilstm_ig_validation_plan.json")
    budget, gauss, fixed, refinement = map(
        load, (BUDGET_PATH, GAUSS_PATH, FIXED_PATH, REFINEMENT_PATH)
    )
    verify_plan(base, ROOT)
    verify_budget(budget, base)
    verify_gauss(gauss, base, budget)
    verify_fixed(fixed, base, gauss)
    verify_refinement(refinement, fixed)
    plan = prepare(base, fixed, refinement) if args.prepare else load(PLAN_PATH)
    verify(plan, base, fixed, refinement)
    references = references_for(budget)

    def audit(record):
        job_id = record["job"]["job_id"]
        ref = references.get(job_id, {}).get("result", {})
        tokens = ref["runs"][-1]["token_attributions"] if ref.get("diagnostic_passed") else None
        return audit_refinement(record, plan, plan["contexts"][job_id], tokens)

    if args.worker_slot is not None:
        if args.worker_slot not in range(90) or args.worker_output is None:
            parser.error("Worker requires slot 0..89 and output")
        worker(plan, base, references, args.worker_slot, args.worker_output)
        return
    imports = {}
    for slot, job in enumerate(refinement["jobs"]):
        path = (
            ROOT
            / "results/large/bilstm_ig_refinement_pilot"
            / refinement["pilot_id"]
            / f"case-{slot}.json"
        )
        source = load(path)
        if source["source_job"] != job or source["runtime"] != plan["runtime"]:
            raise ValueError("Reusable outcome identity differs")
        imports[slot] = {
            "campaign_id": plan["campaign_id"],
            "job": job,
            "runtime": plan["runtime"],
            "context": plan["contexts"][job["job_id"]],
            "origin": "imported",
            "imported_from": {
                "file": path.relative_to(ROOT).as_posix(),
                "fingerprint": fingerprint(path),
            },
            **{
                k: v
                for k, v in source.items()
                if k
                in {
                    "status",
                    "result",
                    "stdout",
                    "stderr",
                    "returncode",
                    "wall_seconds_including_model_load",
                }
            },
        }
    value = run_queue(
        plan,
        ROOT / "results/large/bilstm_ig_diagnostics" / plan["campaign_id"],
        Path(__file__).resolve(),
        ROOT,
        audit,
        imports=imports,
        max_new_cases=args.max_new_cases,
        status_only=not args.run,
    )
    print(json.dumps({k: v for k, v in value.items() if k not in {"files", "by_variant_seed"}}))


if __name__ == "__main__":
    main()
