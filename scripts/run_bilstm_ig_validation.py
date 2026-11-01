"""Run bounded, resumable CPU validation cases; numerical failures stay visible."""

from __future__ import annotations

import argparse
import fcntl
import json
import platform
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from common.runs import _write_json
from neural.bilstm import BiLSTMPredictProba
from neural.bilstm_ig_validation import fingerprint, verify_plan
from scripts.diagnose_bilstm_ig_path import diagnose


def runtime():
    """Prevent silently pooling different CPU/software environments on resume."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "device": "cpu",
        "torch_threads": 4,
        "interop_threads": 1,
    }


def worker(plan, job, output):
    """Validate original bytes, then evaluate exactly one planned baseline case."""
    model_spec = plan["models"][job["model_index"]]
    cohort = plan["cohorts"][model_spec["dataset"]]
    example = cohort["examples"][job["example_index"]]
    root = ROOT / plan["restored_root"]
    checkpoint = root / model_spec["checkpoint"]
    if fingerprint(checkpoint) != model_spec["checkpoint_fingerprint"]:
        raise ValueError("Checkpoint changed")
    if fingerprint(root / cohort["path"]) != cohort["fingerprint"]:
        raise ValueError("Validation data changed")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = BiLSTMPredictProba.load(checkpoint, device=torch.device("cpu"))
    if model.run_id != model_spec["run_id"] or model.dataset_id != model_spec["dataset"]:
        raise ValueError("Loaded checkpoint identity differs")
    item = example["input"]
    if isinstance(item, list):
        item = tuple(item)
    result = diagnose(
        model,
        item,
        example["source_position"],
        local_completeness=True,
        baseline_kind=job["baseline"],
        max_evaluations=plan["protocol"]["max_gradient_evaluations_per_quadrature"],
    )
    result["validation_row_position"] = result.pop("test_row_position")
    result["source_split"] = "val"
    _write_json(output, result)


def read_results(directory, plan, environment):
    """Check indexed bytes and job identities; recover complete unindexed case files."""
    head = directory / "latest.json"
    if head.exists():
        index = json.loads(head.read_text())
        if index["plan_id"] != plan["plan_id"] or index["runtime"] != environment:
            raise ValueError("Plan/runtime differs from existing validation results")
        for name, info in index["files"].items():
            if Path(name).name != name or fingerprint(directory / name) != info:
                raise ValueError("Saved validation result changed")
    jobs = {j["job_id"]: j for j in plan["jobs"]}
    records = {}
    for path in directory.glob("case-*.json"):
        value = json.loads(path.read_text())
        job_id = value["job"]["job_id"]
        if (
            value["plan_id"] != plan["plan_id"]
            or value["runtime"] != environment
            or jobs.get(job_id) != value["job"]
            or path.name != f"case-{job_id}.json"
            or value["status"] not in {"completed", "timeout", "error"}
        ):
            raise ValueError("Saved case context differs")
        records[job_id] = value
    return records


def save_index(directory, plan, environment, records):
    """Keep attempts and numerical successes separate; never hide failed cases."""
    counts = Counter(v["status"] for v in records.values())
    index = {
        "plan_id": plan["plan_id"],
        "runtime": environment,
        "planned_cases": len(plan["jobs"]),
        "attempted_cases": len(records),
        "numerically_passed_cases": sum(
            v.get("result", {}).get("diagnostic_passed", False) for v in records.values()
        ),
        "status_counts": dict(counts),
        "remaining_cases": len(plan["jobs"]) - len(records),
        "all_cases_attempted": len(records) == len(plan["jobs"]),
        "protocol_adopted": False,
        "files": {
            f"case-{key}.json": fingerprint(directory / f"case-{key}.json")
            for key in sorted(records)
        },
    }
    _write_json(directory / "latest.json", index)
    return {k: v for k, v in index.items() if k != "files"}


def run(plan, directory, max_new_cases):
    """Persist each attempt before advancing, with a hard subprocess timeout."""
    environment = runtime()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = read_results(directory, plan, environment)
        if any(v["status"] == "error" for v in records.values()):
            raise ValueError("A saved execution error needs investigation before continuing")
        status = save_index(directory, plan, environment, records)
        started_cases = 0
        for job in plan["jobs"]:
            if job["job_id"] in records:
                continue
            if max_new_cases is not None and started_cases >= max_new_cases:
                break
            started = perf_counter()
            record = {"job": job, "plan_id": plan["plan_id"], "runtime": environment}
            model = plan["models"][job["model_index"]]
            print(
                f"Starting case {job['job_id']} ({len(records) + 1}/{len(plan['jobs'])}) "
                f"{model['variant']} seed={model['seed']} baseline={job['baseline']}",
                flush=True,
            )
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                output = Path(temporary) / "worker.json"
                command = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--worker",
                    job["job_id"],
                    "--worker-output",
                    str(output),
                ]
                try:
                    process = subprocess.run(
                        command,
                        cwd=ROOT,
                        capture_output=True,
                        text=True,
                        timeout=plan["protocol"]["case_timeout_seconds"],
                    )
                    record.update(
                        status="completed" if process.returncode == 0 else "error",
                        stdout=process.stdout,
                        stderr=process.stderr,
                        returncode=process.returncode,
                    )
                    if process.returncode == 0:
                        record["result"] = json.loads(output.read_text())
                except subprocess.TimeoutExpired as error:
                    captured = error.stdout or b""
                    record.update(
                        status="timeout",
                        diagnostic_passed=False,
                        stdout=captured.decode(errors="replace")
                        if isinstance(captured, bytes)
                        else captured,
                    )
            record["wall_seconds_including_model_load"] = perf_counter() - started
            _write_json(directory / f"case-{job['job_id']}.json", record)
            records[job["job_id"]] = record
            status = save_index(directory, plan, environment, records)
            print(json.dumps(status), flush=True)
            started_cases += 1
            if record["status"] == "error":
                raise RuntimeError("Validation worker failed; saved error must be inspected")
        return status


def main():
    """Default to one new diagnostic case; --all explicitly runs the full queue."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-cases", type=int, default=1)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--worker")
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    if args.max_new_cases < 1:
        parser.error("max-new-cases must be positive")
    plan = json.loads((ROOT / "results/bilstm_ig_validation_plan.json").read_text())
    verify_plan(plan, ROOT)
    if args.worker:
        job = next(j for j in plan["jobs"] if j["job_id"] == args.worker)
        worker(plan, job, args.worker_output)
        return
    directory = ROOT / "results/large/bilstm_ig_validation" / plan["plan_id"]
    status = run(plan, directory, 0 if args.status else None if args.all else args.max_new_cases)
    if args.status:
        print(json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
