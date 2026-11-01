"""Small single-writer controller for bounded, immutable diagnostic case files."""

from __future__ import annotations

import fcntl
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from common.runs import _write_json
from neural.bilstm_ig_validation import fingerprint


def run_cases(pilot, base, directory, worker_script, project):
    """Persist timeouts and numerical failures; completed cases are never rerun."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        head = directory / "latest.json"
        index = (
            json.loads(head.read_text())
            if head.exists()
            else {"pilot_id": pilot["pilot_id"], "files": {}}
        )
        if index["pilot_id"] != pilot["pilot_id"]:
            raise ValueError("Pilot identity differs from saved index")
        for name, expected in index["files"].items():
            if Path(name).name != name or fingerprint(directory / name) != expected:
                raise ValueError("Saved pilot case changed")
        records = []
        for slot, job in enumerate(pilot["jobs"]):
            path = directory / f"case-{slot}.json"
            if path.exists():
                record = json.loads(path.read_text())
                if (
                    record["pilot_id"] != pilot["pilot_id"]
                    or record["source_job"] != job
                    or record["runtime"] != pilot["runtime"]
                ):
                    raise ValueError("Saved pilot context differs")
            else:
                model = base["models"][job["model_index"]]
                print(
                    f"Starting {slot + 1}/{len(pilot['jobs'])}: {model['variant']} "
                    f"rank={job['example_index']}",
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
                            timeout=pilot["case_timeout_seconds"],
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
                planned_cases=len(pilot["jobs"]),
                all_cases_attempted=len(records) == len(pilot["jobs"]),
                numerically_passed_cases=sum(
                    r.get("result", {}).get("diagnostic_passed", False) for r in records
                ),
                protocol_adopted=False,
            )
            _write_json(head, index)
            print(json.dumps({k: v for k, v in index.items() if k != "files"}), flush=True)
            if record["status"] == "error":
                raise RuntimeError("Worker error saved; inspect before continuing")
    return index
