"""Atomic, integrity-checked example storage for one exclusively locked XAI job."""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from common.runs import _write_json


def digest(value: Any) -> str:
    """Hash finite canonical JSON without path- or formatting-dependent serialization.

    Args:
        value: JSON-compatible payload.

    Returns:
        SHA-256 of canonical UTF-8 JSON.
    """
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


@contextmanager
def job_lock(namespace: Path):
    """Hold an exclusive nonblocking process lock, automatically released on process death.

    Args:
        namespace: One content-addressed job directory.

    Yields:
        Control while the current macOS/Linux process owns the job.

    Raises:
        RuntimeError: If another process is already writing this job.
    """
    import fcntl

    namespace.mkdir(parents=True, exist_ok=True)
    with (namespace / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This explanation job is already running") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def example_filename(index: int, example_id: str) -> str:
    """Create a safe occurrence filename without placing source IDs into paths.

    Args:
        index: Ordered cohort position.
        example_id: Published unique cohort ID.

    Returns:
        Position and hashed ID filename.
    """
    return f"{index:06d}-{hashlib.sha256(example_id.encode()).hexdigest()[:16]}.json"


def validate_payload(payload: dict, expected: dict, definition: dict) -> None:
    """Check identity, per-example ownership and metric algebra before cache reuse.

    Args:
        payload: Decoded example payload.
        expected: Current example identity/content fields.
        definition: Job definition, including expected metric grid and model binding.

    Raises:
        ValueError: If the payload is incomplete, inconsistent or belongs to another job.
    """
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError("Example cache integrity/identity mismatch")
    if payload.get("experiment_id") != definition["experiment_id"]:
        raise ValueError("Example belongs to another experiment")
    if payload.get("checkpoint_sha256") != definition["checkpoint_sha256"]:
        raise ValueError("Example belongs to another checkpoint")
    parameters = definition["parameters"]
    options = parameters["metrics"]
    expected_keys = {
        (strategy, float(k)) for strategy in options["removals"] for k in options["k_percents"]
    }
    if parameters.get("cost_pilot"):
        timing = payload.get("cost_measurement", {})
        required = (
            "explanation_seconds",
            "metrics_seconds",
            "model_load_seconds",
            "prediction_warmup_seconds",
        )
        if (
            any(
                type(timing.get(k)) not in {int, float}
                or not math.isfinite(timing[k])
                or timing[k] < 0
                for k in required
            )
            or type(timing.get("process_peak_rss_bytes")) is not int
            or timing["process_peak_rss_bytes"] <= 0
            or not isinstance(timing.get("measurement_run_id"), str)
            or not timing["measurement_run_id"]
        ):
            raise ValueError("Invalid cached cost measurement/timing")
        if parameters["runtime"]["device"].startswith("cuda"):
            keys = ("cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes")
            if any(type(timing.get(k)) is not int or timing[k] <= 0 for k in keys):
                raise ValueError("Invalid CUDA peak measurement")
            if timing[keys[1]] < timing[keys[0]]:
                raise ValueError("Invalid CUDA reserved/allocated peak measurement")
    records = payload.get("records", [])
    if (
        len(records) != len(expected_keys)
        or {(r["removal"], r["k_percent"]) for r in records} != expected_keys
    ):
        raise ValueError("Cached metric grid is incomplete or duplicated")
    explanation = payload["explanation"]
    target = explanation["metadata"]["target_index"]
    for record in records:
        if (
            record.get("example_id") != expected["example_id"]
            or record.get("example_index") != expected["example_index"]
            or record.get("experiment_id") != definition["experiment_id"]
            or record.get("checkpoint_sha256") != definition["checkpoint_sha256"]
            or record.get("target_index") != target
            or record.get("ranking") != options["ranking"]
            or record.get("method") != definition["method"]
        ):
            raise ValueError("Cached metric identity mismatch")
        if record.get("mask_token") != (
            options["mask_token"] if record["removal"] == "mask" else None
        ):
            raise ValueError("Cached metric mask mismatch")
        original = record["original_target_probability"]
        for metric, prefix in (("comprehensiveness", "removed"), ("sufficiency", "retained")):
            changed = record[f"{prefix}_target_probability"]
            if not all(math.isfinite(v) for v in (original, changed, record[metric])):
                raise ValueError("Nonfinite cached metric")
            if (
                not 0 <= original <= 1
                or not 0 <= changed <= 1
                or not math.isclose(record[metric], original - changed, abs_tol=1e-12)
            ):
                raise ValueError("Cached metric probability algebra mismatch")


def load_examples(progress: Path, expected: list[dict], definition: dict) -> dict[int, dict]:
    """Validate every committed example before any missing example is recomputed.

    Args:
        progress: Persistent progress directory.
        expected: Cohort examples in stable order.
        definition: Complete immutable experiment definition.

    Returns:
        Validated payloads keyed by ordered index.

    Raises:
        ValueError: If any example checksum, identity or filename is inconsistent.
    """
    directory = progress / "examples"
    directory.mkdir(exist_ok=True)
    names = {example_filename(e["example_index"], e["example_id"]): e for e in expected}
    if {p.name for p in directory.glob("*.json")} - set(names):
        raise ValueError("Unexpected example file in progress directory")
    completed = {}
    for name, identity in names.items():
        path = directory / name
        if not path.exists():
            continue
        envelope = json.loads(path.read_text())
        payload = envelope["payload"]
        if envelope.get("sha256") != digest(payload):
            raise ValueError("Example cache SHA-256 integrity mismatch")
        validate_payload(payload, identity, definition)
        completed[identity["example_index"]] = payload
    return completed


def save_example(progress: Path, payload: dict, expected: dict, definition: dict) -> None:
    """Commit a complete example atomically, never replacing an existing completion.

    Args:
        progress: Persistent job directory.
        payload: Explanation and all requested metric rows.
        expected: Expected example identity.
        definition: Immutable experiment definition.

    Raises:
        FileExistsError: If an example was already committed.
    """
    validate_payload(payload, expected, definition)
    path = (
        progress / "examples" / example_filename(expected["example_index"], expected["example_id"])
    )
    if path.exists():
        raise FileExistsError("Completed example cannot be overwritten")
    _write_json(path, {"schema_version": 1, "sha256": digest(payload), "payload": payload})
