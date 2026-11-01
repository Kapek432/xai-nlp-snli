"""Run four predeclared PAD cases with a larger budget, preserving the original study."""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.runs import _write_json
from neural.bilstm_ig_validation import digest, fingerprint, verify_plan
from scripts.analyze_bilstm_ig_validation import criterion_failures
from scripts.run_bilstm_ig_validation import runtime, worker

PLAN_PATH = ROOT / "results/bilstm_ig_budget_pilot_plan.json"


def select_jobs(plan):
    """Pick the exact two variants, seed42 and shortest/longest fixed cohort ranks."""
    selected = []
    for variant in ("cdsc_e--bilstm--b--fasttext", "snli--bilstm--b--glove"):
        mi = next(
            i
            for i, model in enumerate(plan["models"])
            if model["variant"] == variant and model["seed"] == 42
        )
        for ei in (0, 5):
            selected.append(
                next(
                    job
                    for job in plan["jobs"]
                    if job["model_index"] == mi
                    and job["example_index"] == ei
                    and job["baseline"] == "pad"
                )
            )
    return selected


def prepare(base):
    """Freeze a separate identity; increase only the per-quadrature evaluation cap."""
    directory = ROOT / "results/large/bilstm_ig_validation" / base["plan_id"]
    index = json.loads((directory / "latest.json").read_text())
    selected = select_jobs(base)
    core = {
        "protocol_id": "bilstm_ig_budget_pilot_v1",
        "source_plan_id": base["plan_id"],
        "source_plan_fingerprint": fingerprint(ROOT / "results/bilstm_ig_validation_plan.json"),
        "source_index_fingerprint": fingerprint(directory / "latest.json"),
        "runtime": index["runtime"],
        "baseline": "pad",
        "training_seed": 42,
        "max_gradient_evaluations_per_quadrature": 8192,
        "case_timeout_seconds": 180,
        "interpretation": "exploratory post-validation budget calibration; no global adoption",
        "source_files": {
            name: fingerprint(ROOT / name)
            for name in (
                "scripts/pilot_bilstm_ig_budget.py",
                "scripts/analyze_bilstm_ig_validation.py",
            )
        },
        "source_case_files": {
            f"case-{j['job_id']}.json": index["files"][f"case-{j['job_id']}.json"] for j in selected
        },
        "jobs": selected,
    }
    pilot = {"pilot_id": digest(core), **core}
    if PLAN_PATH.exists() and json.loads(PLAN_PATH.read_text()) != pilot:
        raise ValueError("A different pilot plan already exists; preserve it before a new version")
    _write_json(PLAN_PATH, pilot)
    return pilot


def verify(pilot, base):
    """Reject changed code, baseline study bytes, runtime or selected cases."""
    if digest({k: v for k, v in pilot.items() if k != "pilot_id"}) != pilot["pilot_id"]:
        raise ValueError("Pilot identity differs")
    if pilot["source_plan_id"] != base["plan_id"] or pilot["jobs"] != select_jobs(base):
        raise ValueError("Pilot selection differs")
    source = ROOT / "results/large/bilstm_ig_validation" / base["plan_id"]
    if (
        fingerprint(ROOT / "results/bilstm_ig_validation_plan.json")
        != pilot["source_plan_fingerprint"]
        or fingerprint(source / "latest.json") != pilot["source_index_fingerprint"]
    ):
        raise ValueError("Baseline study changed")
    for name, info in pilot["source_files"].items():
        if fingerprint(ROOT / name) != info:
            raise ValueError("Pilot source changed")
    for name, info in pilot["source_case_files"].items():
        if fingerprint(source / name) != info:
            raise ValueError("Baseline case changed")
    if runtime() != pilot["runtime"]:
        raise ValueError("Runtime changed since the source experiment")


def run(pilot, base):
    """Save every attempted case and its hash before advancing; skip saved cases."""
    directory = ROOT / "results/large/bilstm_ig_budget_pilot" / pilot["pilot_id"]
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index_path = directory / "latest.json"
        index = (
            json.loads(index_path.read_text())
            if index_path.exists()
            else {"pilot_id": pilot["pilot_id"], "files": {}}
        )
        if index["pilot_id"] != pilot["pilot_id"]:
            raise ValueError("Saved pilot index differs")
        for name, info in index["files"].items():
            if Path(name).name != name or fingerprint(directory / name) != info:
                raise ValueError("Saved pilot result changed")
        records = []
        for slot, job in enumerate(pilot["jobs"]):
            path = directory / f"case-{slot}.json"
            if path.exists():
                record = json.loads(path.read_text())
                if record["pilot_id"] != pilot["pilot_id"] or record["source_job"] != job:
                    raise ValueError("Saved pilot context differs")
            else:
                model = base["models"][job["model_index"]]
                print(
                    f"Starting pilot {slot + 1}/4: {model['variant']} rank={job['example_index']}",
                    flush=True,
                )
                started = perf_counter()
                record = {
                    "pilot_id": pilot["pilot_id"],
                    "source_job": job,
                    "runtime": pilot["runtime"],
                }
                with tempfile.TemporaryDirectory(dir=directory) as temporary:
                    output = Path(temporary) / "worker.json"
                    command = [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--worker-slot",
                        str(slot),
                        "--worker-output",
                        str(output),
                    ]
                    try:
                        completed = subprocess.run(
                            command,
                            cwd=ROOT,
                            capture_output=True,
                            text=True,
                            timeout=pilot["case_timeout_seconds"],
                        )
                        record.update(
                            status="completed" if completed.returncode == 0 else "error",
                            stdout=completed.stdout,
                            stderr=completed.stderr,
                            returncode=completed.returncode,
                        )
                        if completed.returncode == 0:
                            result = json.loads(output.read_text())
                            failures = criterion_failures(result, base["protocol"]["criteria"])
                            if result["diagnostic_passed"] != (not failures):
                                raise ValueError("Pilot verdict differs from original criteria")
                            record.update(result=result, failed_criteria=failures)
                    except subprocess.TimeoutExpired as error:
                        captured = error.stdout or b""
                        record.update(
                            status="timeout",
                            failed_criteria=["timeout"],
                            stdout=captured.decode(errors="replace")
                            if isinstance(captured, bytes)
                            else captured,
                        )
                record["wall_seconds_including_model_load"] = perf_counter() - started
                _write_json(path, record)
            records.append(record)
            index.update(
                files={
                    f"case-{i}.json": fingerprint(directory / f"case-{i}.json")
                    for i in range(len(records))
                },
                attempted_cases=len(records),
                planned_cases=4,
                numerically_passed_cases=sum(
                    r.get("result", {}).get("diagnostic_passed", False) for r in records
                ),
                all_cases_attempted=len(records) == 4,
                protocol_adopted=False,
            )
            _write_json(index_path, index)
            print(json.dumps({k: v for k, v in index.items() if k != "files"}), flush=True)
            if record["status"] == "error":
                raise RuntimeError("Saved pilot worker error needs investigation")
    return directory, records, index


def main():
    """Prepare or run the four cases, with isolated workers and the same time limit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--worker-slot", type=int)
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    base = json.loads((ROOT / "results/bilstm_ig_validation_plan.json").read_text())
    verify_plan(base, ROOT)
    pilot = prepare(base) if args.prepare else json.loads(PLAN_PATH.read_text())
    verify(pilot, base)
    if args.worker_slot is not None:
        if args.worker_slot not in range(4) or args.worker_output is None:
            parser.error("worker requires a slot 0..3 and output")
        effective = copy.deepcopy(base)
        effective["protocol"]["max_gradient_evaluations_per_quadrature"] = pilot[
            "max_gradient_evaluations_per_quadrature"
        ]
        worker(effective, pilot["jobs"][args.worker_slot], args.worker_output)
    elif args.run:
        run(pilot, base)
    else:
        print(json.dumps({"pilot_id": pilot["pilot_id"], "planned_cases": 4}))


if __name__ == "__main__":
    main()
