"""Single-writer, bounded diagnostic queue with immutable audited IG outcomes."""

from __future__ import annotations

import fcntl
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from common.runs import _write_json
from eval.ig_outcomes import summarize_outcomes
from neural.bilstm_ig_validation import fingerprint


def validate_record(record, plan, slot, audit):
    """Reject mismatched provenance and recompute quantitative accessibility."""
    job = plan["jobs"][slot]
    if (
        record["campaign_id"] != plan["campaign_id"]
        or record["job"] != job
        or record["runtime"] != plan["runtime"]
        or record["context"] != plan["contexts"][job["job_id"]]
        or record["origin"] not in {"measured", "imported"}
        or record["status"] not in {"completed", "timeout", "error"}
    ):
        raise ValueError("Saved diagnostic context differs")
    outcome = audit(record)
    # JSON arrays become lists; normalize only the dataclass tuple fields.
    encoded = json.loads(json.dumps(asdict(outcome)))
    if "outcome" in record and record["outcome"] != encoded:
        raise ValueError("Saved numerical outcome differs from audit")
    return outcome, encoded


def snapshot(plan, records, audit):
    """Retain full planned coverage and separate imported from fresh measurements."""
    outcomes = [validate_record(record, plan, slot, audit)[0] for slot, record in records.items()]
    coverage = summarize_outcomes(
        [j["job_id"] for j in plan["jobs"]], outcomes, protocol_id=plan["campaign_id"]
    )
    groups = {}
    for job in plan["jobs"]:
        ctx = plan["contexts"][job["job_id"]]
        groups.setdefault((ctx["variant"], ctx["seed"]), []).append(job["job_id"])
    return {
        "campaign_id": plan["campaign_id"],
        "coverage": coverage,
        "all_cases_attempted": len(records) == len(plan["jobs"]),
        "imported_cases": sum(r["origin"] == "imported" for r in records.values()),
        "measured_cases": sum(r["origin"] == "measured" for r in records.values()),
        "protocol_adopted": False,
        "scientific_metrics_computed": False,
        "by_variant_seed": [
            {
                "variant": variant,
                "seed": seed,
                **summarize_outcomes(
                    ids, [o for o in outcomes if o.case_id in ids], protocol_id=plan["campaign_id"]
                ),
            }
            for (variant, seed), ids in sorted(groups.items())
        ],
    }


def run_queue(
    plan,
    directory,
    worker_script,
    project,
    audit,
    *,
    imports=None,
    max_new_cases=1,
    status_only=False,
):
    """Resume all saved statuses; hard-time each new worker and publish after every case.

    max_new_cases=0 imports/reconciles only. A saved execution error blocks new
    work until inspected; timeout and numerical failure remain terminal outcomes.
    An atomically saved but unindexed case is recovered after a controller crash.
    """
    if type(max_new_cases) is not int or max_new_cases < 0:
        raise ValueError("max_new_cases must be a nonnegative integer")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        head = directory / "latest.json"
        expected_names = {f"case-{i}.json" for i in range(len(plan["jobs"]))}
        index = json.loads(head.read_text()) if head.exists() else None
        if index is not None:
            if index["campaign_id"] != plan["campaign_id"]:
                raise ValueError("Saved index campaign differs")
            for name, info in index["files"].items():
                if name not in expected_names or fingerprint(directory / name) != info:
                    raise ValueError("Indexed diagnostic case changed")
        if any(p.name not in expected_names for p in directory.glob("case-*.json")):
            raise ValueError("Unplanned case files")
        records = {}
        for slot in range(len(plan["jobs"])):
            path = directory / f"case-{slot}.json"
            if path.exists():
                record = json.loads(path.read_text())
                validate_record(record, plan, slot, audit)
                records[slot] = record

        def publish():
            value = snapshot(plan, records, audit)
            value["files"] = {
                f"case-{slot}.json": fingerprint(directory / f"case-{slot}.json")
                for slot in sorted(records)
            }
            _write_json(head, value)
            return value

        if status_only:
            return snapshot(plan, records, audit)
        for slot, source in (imports or {}).items():
            _, encoded = validate_record(source, plan, slot, audit)
            source = {**source, "outcome": encoded}
            if slot in records:
                if records[slot] != source:
                    raise ValueError("Saved import differs from immutable source")
            else:
                _write_json(directory / f"case-{slot}.json", source)
                records[slot] = source
        value = publish()
        if any(r["status"] == "error" for r in records.values()):
            raise RuntimeError("Saved worker error blocks further execution; inspect the case")
        new_cases = 0
        for slot, job in enumerate(plan["jobs"]):
            if slot in records:
                continue
            if new_cases >= max_new_cases:
                break
            print(
                json.dumps({"event": "case_started", "slot": slot, "job_id": job["job_id"]}),
                flush=True,
            )
            started = perf_counter()
            record = {
                "campaign_id": plan["campaign_id"],
                "job": job,
                "runtime": plan["runtime"],
                "context": plan["contexts"][job["job_id"]],
                "origin": "measured",
            }
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                output = Path(temporary) / "worker.json"
                command = [
                    sys.executable,
                    "-u",
                    str(worker_script),
                    "--worker-slot",
                    str(slot),
                    "--worker-output",
                    str(output),
                ]
                try:
                    process = subprocess.run(
                        command,
                        cwd=project,
                        capture_output=True,
                        text=True,
                        timeout=plan["case_timeout_seconds"],
                    )
                    record.update(
                        status="completed" if process.returncode == 0 else "error",
                        stdout=process.stdout,
                        stderr=process.stderr,
                        returncode=process.returncode,
                    )
                    if process.returncode == 0:
                        # Malformed output is an engineering failure, not missing numerical data.
                        try:
                            record["result"] = json.loads(output.read_text())
                            validate_record(record, plan, slot, audit)
                        except (OSError, ValueError, KeyError, TypeError) as error:
                            record.pop("result", None)
                            record.update(status="error", output_error=str(error))
                except subprocess.TimeoutExpired as error:
                    stdout = error.stdout or ""
                    record.update(
                        status="timeout",
                        stdout=stdout.decode(errors="replace")
                        if isinstance(stdout, bytes)
                        else stdout,
                    )
            record["wall_seconds_including_model_load"] = perf_counter() - started
            _, record["outcome"] = validate_record(record, plan, slot, audit)
            _write_json(directory / f"case-{slot}.json", record)
            records[slot] = record
            new_cases += 1
            value = publish()
            print(
                json.dumps({"event": "case_saved", "slot": slot, "coverage": value["coverage"]}),
                flush=True,
            )
            if record["status"] == "error":
                raise RuntimeError("Worker error saved; inspect before continuing")
        return value
