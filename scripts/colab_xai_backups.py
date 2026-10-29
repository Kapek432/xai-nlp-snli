"""Verified local snapshot storage independent of ephemeral Colab runtimes."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from zipfile import ZipFile

from common.archives import verified_archive
from scripts.colab_xai_remote import fingerprint

OUTPUT_MANIFEST = "xai_evaluation_output_manifest.json"


def input_digest(manifest):
    """Bind backups to finite canonical JSON of one immutable input manifest."""
    import hashlib

    return hashlib.sha256(
        json.dumps(
            manifest, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


class BackupStore:
    """Keep two validated snapshots; promote metadata only after durable transfer."""

    def __init__(self, directory, manifest):
        self.directory = Path(directory).resolve()
        self.manifest = manifest
        self.input_id = input_digest(manifest)
        (self.directory / "snapshots").mkdir(parents=True, exist_ok=True)

    def _index(self):
        path = self.directory / "latest.json"
        if not path.exists():
            return {"input_id": self.input_id, "history": []}
        value = json.loads(path.read_text())
        if value.get("input_id") != self.input_id or not isinstance(value.get("history"), list):
            raise ValueError("Backup index input binding mismatch")
        for entry in value["history"]:
            if (
                not re.fullmatch(r"[0-9a-f]{64}\.zip", entry["name"])
                or entry["name"] != entry["sha256"] + ".zip"
            ):
                raise ValueError("Unsafe backup index path")
        return value

    def latest(self):
        """Return the last verified copy, rejecting damaged data or path metadata."""
        history = self._index()["history"]
        if not history:
            return None
        entry = history[0]
        path = self.directory / "snapshots" / entry["name"]
        if fingerprint(path) != {k: entry[k] for k in ("size", "sha256")}:
            raise ValueError("Latest backup checksum mismatch")
        return path

    def validate(self, path):
        """Verify ZIP inventory/bytes and immutable input binding before any promotion."""
        with verified_archive(path, OUTPUT_MANIFEST) as (_, value):
            if (
                value.get("kind") != "xai_evaluation_output"
                or value.get("dataset_id") != self.manifest["dataset_id"]
                or value.get("input_id") != self.input_id
            ):
                raise ValueError("Snapshot input binding mismatch")
            ids = value.get("job_ids", [])
            pattern = re.escape(self.manifest["protocol_id"]) + r"--xai--[0-9a-f]{64}"
            if len(ids) != len(set(ids)) or any(not re.fullmatch(pattern, i) for i in ids):
                raise ValueError("Invalid backup job inventory")
            prefixes = [f"results/experiments/{i}/" for i in ids] + [
                f"results/xai_colab/{self.manifest['dataset_id']}/{self.input_id}/"
            ]
            if any(not n.startswith(tuple(prefixes)) for n in value["files"]):
                raise ValueError("Unexpected backup file path")
            if value.get("complete") and not (
                value.get("cuda_check_passed")
                and value.get("pilot_complete")
                and value.get("completed_research_jobs") == 39
            ):
                raise ValueError("Invalid complete snapshot status")
            return value

    def accept(self, candidate, receipt, nonce):
        """Reject bad/stale downloads, then atomically promote and rotate own snapshots."""
        if receipt.get("nonce") != nonce:
            raise ValueError("Stale transfer nonce")
        info = fingerprint(candidate)
        if info != {k: receipt.get(k) for k in ("size", "sha256")}:
            raise ValueError("Download checksum mismatch")
        output = self.validate(candidate)
        previous = self._index()
        if previous["history"]:
            old = previous["history"][0]
            if old["complete"] and not output["complete"]:
                raise ValueError("Cannot replace completed results with partial progress")
            if old.get("runtime") and old["runtime"] != output.get("runtime"):
                raise ValueError("Backup runtime changed; refusing mixed contexts")
            for key in ("completed_research_jobs", "completed_pilot_jobs"):
                if output.get(key, 0) < old.get(key, 0):
                    raise ValueError("Backup would roll back completed tasks")
            # Completed-job counters cannot detect rollback inside an unfinished job.
            with ZipFile(self.latest()) as archive:
                previous_output = json.loads(archive.read(OUTPUT_MANIFEST))
            immutable_progress = {
                name: value
                for name, value in previous_output["files"].items()
                if "/progress/examples/" in name or name.endswith("/progress/state.json")
            }
            if any(
                output["files"].get(name) != value for name, value in immutable_progress.items()
            ):
                raise ValueError("Backup would remove or change saved per-example progress")
        target = self.directory / "snapshots" / (info["sha256"] + ".zip")
        if target.exists():
            if fingerprint(target) != info:
                raise ValueError("Existing backup is corrupt")
            if Path(candidate).resolve() != target.resolve():
                Path(candidate).unlink()
        else:
            with Path(candidate).open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(candidate, target)
        entry = {
            "name": target.name,
            **info,
            **{
                key: output.get(key)
                for key in (
                    "complete",
                    "runtime",
                    "completed_research_jobs",
                    "completed_pilot_jobs",
                )
            },
        }
        history = [entry] + [v for v in previous["history"] if v["name"] != target.name]
        value = {"input_id": self.input_id, "history": history[:2]}
        fd, temp = tempfile.mkstemp(prefix=".index-", dir=self.directory)
        try:
            with os.fdopen(fd, "w") as stream:
                stream.write(json.dumps(value, indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.directory / "latest.json")
        finally:
            Path(temp).unlink(missing_ok=True)
        for old in history[2:]:
            (self.directory / "snapshots" / old["name"]).unlink(missing_ok=True)
        self.last_output = output
        return target
