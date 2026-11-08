"""Validate frozen Gauss gates on all 90 B/PAD cases, reusing the four measured cases."""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from common.runs import _write_json
from neural.bilstm import BiLSTMPredictProba
from neural.bilstm_ig_validation import digest, fingerprint, verify_plan
from scripts.ig_pilot_controller import run_cases
from scripts.pilot_bilstm_ig_budget import PLAN_PATH as BUDGET_PATH
from scripts.pilot_bilstm_ig_budget import verify as verify_budget
from scripts.pilot_bilstm_ig_gauss import PLAN_PATH as GAUSS_PATH
from scripts.pilot_bilstm_ig_gauss import measure
from scripts.pilot_bilstm_ig_gauss import verify as verify_gauss

PLAN_PATH = ROOT / "results/bilstm_ig_gauss_B_validation_plan.json"
METHOD_KEYS = (
    "runtime",
    "captum_version",
    "rule",
    "steps",
    "captum_reference_steps",
    "baseline",
    "dtype",
    "case_timeout_seconds",
    "criteria",
    "captum_parity",
    "converged_simpson_reference_token_tolerance",
    "simpson_error_estimator_gate_applies",
)


def select_jobs(base, gauss):
    """Retain all B variants/seeds/length ranks, with reusable cases first."""
    selected = [
        job
        for job in base["jobs"]
        if job["baseline"] == "pad" and "--b--" in base["models"][job["model_index"]]["variant"]
    ]
    identities = {j["job_id"] for j in selected}
    reused = gauss["jobs"]
    if (
        len(selected) != 90
        or len(identities) != 90
        or len(reused) != 4
        or not all(job in selected for job in reused)
        or len({job["job_id"] for job in reused}) != 4
    ):
        raise ValueError("Require complete 90-case B/PAD matrix and four unique reusable cases")
    reused_ids = {job["job_id"] for job in reused}
    return reused + [job for job in selected if job["job_id"] not in reused_ids]


def prepare(base, gauss):
    """Freeze full B coverage without changing any accepted pilot rule or gate."""
    source = ROOT / "results/large/bilstm_ig_gauss_pilot" / gauss["pilot_id"]
    index = json.loads((source / "latest.json").read_text())
    if not index["all_cases_attempted"] or index["attempted_cases"] != 4:
        raise ValueError("Source Gauss pilot incomplete")
    core = {
        "protocol_id": "bilstm_ig_gauss_B_validation_v1",
        "source_plan_id": base["plan_id"],
        "source_gauss_pilot_id": gauss["pilot_id"],
        **{key: gauss[key] for key in METHOD_KEYS},
        "jobs": select_jobs(base, gauss),
        "planned_cases": 90,
        "reused_cases": 4,
        "new_cases_to_execute": 86,
        "interpretation": (
            "all fixed B/PAD validation cases; no population inference or automatic adoption"
        ),
        "reuse_policy": "all four source outcomes retained, independent of numerical success",
        "protocol_adopted": False,
        "source_index_fingerprint": fingerprint(source / "latest.json"),
        "source_case_files": index["files"],
        "source_files": {"scripts/run_bilstm_ig_gauss_validation.py": fingerprint(Path(__file__))},
    }
    campaign = {"pilot_id": digest(core), **core}
    if PLAN_PATH.exists() and json.loads(PLAN_PATH.read_text()) != campaign:
        raise ValueError("Different B validation plan exists; preserve it before a new version")
    _write_json(PLAN_PATH, campaign)
    return campaign


def verify(campaign, base, gauss):
    """Check exact method equivalence, source bytes and complete frozen B coverage."""
    if digest({k: v for k, v in campaign.items() if k != "pilot_id"}) != campaign["pilot_id"]:
        raise ValueError("B validation identity differs")
    if (
        campaign["source_plan_id"] != base["plan_id"]
        or campaign["source_gauss_pilot_id"] != gauss["pilot_id"]
        or campaign["jobs"] != select_jobs(base, gauss)
    ):
        raise ValueError("B validation coverage differs")
    if any(campaign[key] != gauss[key] for key in METHOD_KEYS):
        raise ValueError("Rule or criteria differ from source Gauss pilot")
    for name, expected in campaign["source_files"].items():
        if fingerprint(ROOT / name) != expected:
            raise ValueError("B validation source changed")
    source = ROOT / "results/large/bilstm_ig_gauss_pilot" / gauss["pilot_id"]
    index = json.loads((source / "latest.json").read_text())
    if (
        fingerprint(source / "latest.json") != campaign["source_index_fingerprint"]
        or index["files"] != campaign["source_case_files"]
    ):
        raise ValueError("Reusable source index changed")
    for name, expected in campaign["source_case_files"].items():
        if Path(name).name != name or fingerprint(source / name) != expected:
            raise ValueError("Reusable source case changed")


def reused_record(source, campaign, slot, source_fingerprint):
    """Add provenance in a new envelope; keep the measured payload and verdict intact."""
    if (
        source["source_job"] != campaign["jobs"][slot]
        or source["runtime"] != campaign["runtime"]
        or source["status"] not in {"completed", "timeout"}
    ):
        raise ValueError("Reusable case is incompatible")
    record = copy.deepcopy(source)
    record["pilot_id"] = campaign["pilot_id"]
    record["imported_from"] = {
        "pilot_id": campaign["source_gauss_pilot_id"],
        "file": f"case-{slot}.json",
        "fingerprint": source_fingerprint,
    }
    return record


def seed_reuse(campaign, gauss, directory):
    """Import each verified source outcome exactly once under the local writer lock."""
    directory.mkdir(parents=True, exist_ok=True)
    source = ROOT / "results/large/bilstm_ig_gauss_pilot" / gauss["pilot_id"]
    with (directory / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for slot in range(4):
            name = f"case-{slot}.json"
            expected = reused_record(
                json.loads((source / name).read_text()),
                campaign,
                slot,
                campaign["source_case_files"][name],
            )
            destination = directory / name
            if destination.exists():
                if json.loads(destination.read_text()) != expected:
                    raise ValueError("Existing imported result conflicts with source")
            else:
                _write_json(destination, expected)


def execute_worker(campaign, base, budget, slot, output):
    """Run the unchanged measured rule for one new model/seed/example combination."""
    job = campaign["jobs"][slot]
    spec = base["models"][job["model_index"]]
    example = base["cohorts"][spec["dataset"]]["examples"][job["example_index"]]
    checkpoint = ROOT / base["restored_root"] / spec["checkpoint"]
    if fingerprint(checkpoint) != spec["checkpoint_fingerprint"]:
        raise ValueError("Checkpoint changed")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = BiLSTMPredictProba.load(checkpoint, device=torch.device("cpu"))
    if model.run_id != spec["run_id"] or model.dataset_id != spec["dataset"]:
        raise ValueError("Loaded checkpoint differs")
    reference = {}
    for reference_slot, reference_job in enumerate(budget["jobs"]):
        if reference_job == job:
            path = (
                ROOT
                / "results/large/bilstm_ig_budget_pilot"
                / budget["pilot_id"]
                / f"case-{reference_slot}.json"
            )
            reference = json.loads(path.read_text())
            break
    item = example["input"]
    item = tuple(item) if isinstance(item, list) else item
    result = measure(model, item, campaign, reference)
    result["validation_row_position"] = example["source_position"]
    _write_json(output, result)


def status(campaign, directory):
    """Read an atomic status snapshot without acquiring the active controller lock."""
    head = directory / "latest.json"
    if not head.exists():
        return {
            "pilot_id": campaign["pilot_id"],
            "planned_cases": 90,
            "attempted_cases": 0,
            "reusable_cases_available": 4,
            "new_cases_planned": 86,
        }
    index = json.loads(head.read_text())
    if index["pilot_id"] != campaign["pilot_id"]:
        raise ValueError("Status identity differs")
    for name, expected in index["files"].items():
        if Path(name).name != name or fingerprint(directory / name) != expected:
            raise ValueError("Indexed validation case changed")
    return {
        **{k: v for k, v in index.items() if k != "files"},
        "imported_cases": min(4, index["attempted_cases"]),
        "new_cases_attempted": max(0, index["attempted_cases"] - 4),
    }


def main():
    """Prepare, execute or inspect the bounded 90-case campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--worker-slot", type=int)
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    if args.run and args.status:
        parser.error("Choose run or status")
    base = json.loads((ROOT / "results/bilstm_ig_validation_plan.json").read_text())
    budget = json.loads(BUDGET_PATH.read_text())
    gauss = json.loads(GAUSS_PATH.read_text())
    verify_plan(base, ROOT)
    verify_budget(budget, base)
    verify_gauss(gauss, base, budget)
    campaign = prepare(base, gauss) if args.prepare else json.loads(PLAN_PATH.read_text())
    verify(campaign, base, gauss)
    directory = ROOT / "results/large/bilstm_ig_gauss_B_validation" / campaign["pilot_id"]
    if args.worker_slot is not None:
        if args.worker_slot not in range(90) or args.worker_output is None:
            parser.error("Worker requires slot 0..89 and output")
        execute_worker(campaign, base, budget, args.worker_slot, args.worker_output)
    elif args.run:
        seed_reuse(campaign, gauss, directory)
        run_cases(campaign, base, directory, Path(__file__).resolve(), ROOT)
    else:
        print(json.dumps(status(campaign, directory)), flush=True)


if __name__ == "__main__":
    main()
