"""Incremental, checksummed backups of completed portable BiLSTM training jobs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from common.archives import extract_verified, verified_archive, write_archive
from common.experiments import ExperimentIdentity, ModelVariant
from common.runs import _write_json, fingerprint_files

ARCHIVE_MANIFEST = "bilstm_training_backup_manifest.json"


def _safe(root: Path, name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError("Unsafe training backup path")
    value = (root / path).resolve()
    if not value.is_relative_to(root.resolve()):
        raise ValueError("Training path escaped root")
    return value


def _fingerprint(path: Path) -> dict:
    return fingerprint_files([path], path.parent)[path.name]


def _identity(value: dict) -> ExperimentIdentity:
    experiment = ExperimentIdentity(
        value["protocol_id"],
        ModelVariant(**value["variant"]),
        value["training_seed"],
        value["phase"],
        parameters=value["parameters"],
    )
    if experiment.to_dict() != value:
        raise ValueError("Training experiment identity differs")
    if value["parameters"]["context"].get("storage_schema") != 2:
        raise ValueError("Only portable storage schema 2 may be backed up")
    return experiment


def completed_history(root: Path, directory: Path, bundle: dict) -> tuple[dict, list[Path]]:
    """Check completed weights, result, sources and exact immutable bundle inputs."""
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("kind") != "bilstm_variant" or manifest.get("status") != "completed":
        raise ValueError("Only completed BiLSTM histories may be backed up")
    identity = _identity(manifest["experiment"])
    run_id = manifest["run_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Unsafe run ID")
    expected_dir = f"results/experiments/{identity.experiment_id}/runs/{run_id}"
    if directory.resolve() != _safe(root, expected_dir):
        raise ValueError("History directory differs from identity")
    if any(
        bundle["files"].get(name) != info for name, info in manifest["source_fingerprints"].items()
    ):
        raise ValueError("Training source differs from immutable input bundle")
    for name, info in manifest["inputs"].items():
        if name.startswith("results/bilstm_variants/") and name.endswith("/selection.json"):
            if _fingerprint(_safe(root, name)) != info:
                raise ValueError("Training selection changed")
        elif bundle["files"].get(name) != info:
            raise ValueError("Training data/vector input differs from bundle")
    files = [manifest_path]
    for name, info in manifest["outputs"].items():
        path = _safe(directory, name)
        if _fingerprint(path) != info:
            raise ValueError("Training output checksum mismatch")
        files.append(path)
    for name, info in manifest["source_fingerprints"].items():
        path = _safe(directory / "source", name)
        if _fingerprint(path) != info:
            raise ValueError("Training source snapshot checksum mismatch")
        files.append(path)
    result = json.loads((directory / "result.json").read_text())
    checkpoint = identity.artifact_directory(Path("models/experiments"), run_id) / "model.pt"
    if (
        result.get("experiment") != identity.to_dict()
        or result.get("run_id") != run_id
        or result.get("checkpoint") != checkpoint.as_posix()
        or result.get("history_directory") != expected_dir
    ):
        raise ValueError("Result paths/identity are not portable")
    published = _safe(root, result["checkpoint"])
    if _fingerprint(published) != manifest["outputs"]["model.pt"]:
        raise ValueError("Published checkpoint differs from completed history")
    return manifest, files


def _validate_selection(stage: Path, path: Path):
    value = json.loads(path.read_text())
    trials = value.get("trials", [])
    if value.get("selection_split") != "val" or not trials:
        raise ValueError("Invalid backed-up validation selection")
    context = trials[0]["experiment"]["parameters"]["context"]
    digest = hashlib.sha256(
        json.dumps(context, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    variant = trials[0]["experiment"]["variant_id"]
    if (
        value.get("context_id") != digest
        or path.parent.name != digest
        or path.parent.parent.name != variant
    ):
        raise ValueError("Selection context/path mismatch")
    if len(trials) != len(context["grid"]):
        raise ValueError("Selection contains an incomplete tuning grid")
    for trial, parameters in zip(trials, context["grid"], strict=True):
        original = json.loads(
            (_safe(stage, trial["history_directory"]) / "result.json").read_text()
        )
        if (
            trial != original
            or trial.get("stage") != "tuning"
            or trial["hparams"] != parameters
            or trial["experiment"]["parameters"]["context"] != context
        ):
            raise ValueError("Selection differs from completed tuning history")
    metric = context["grid"][0]["selection_metric"]
    best = max(trials, key=lambda trial: trial["metrics"]["val"][metric])
    if (
        value.get("best") != best
        or value.get("run_id") != best["run_id"]
        or value.get("metric") != metric
    ):
        raise ValueError("Selection winner differs from validation scores")


def _durable_json(path: Path, value: dict):
    fd, name = tempfile.mkstemp(prefix=".head-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


class TrainingBackups:
    """Store immutable per-run archives and two metadata heads for a single writer.

    A checkpoint is archived once, not copied into every full snapshot. A changed
    head stops a writer instead of silently replacing another controller's work.
    """

    def __init__(self, directory: Path, bundle: dict):
        self.directory = directory.resolve() / bundle["bundle_id"]
        self.bundle = bundle
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "objects").mkdir(exist_ok=True)
        self.head = self._load()
        self.expected = self._head_digest()

    def _head_digest(self):
        path = self.directory / "latest.json"
        return _fingerprint(path) if path.exists() else None

    def _load(self):
        path = self.directory / "latest.json"
        if not path.exists():
            if (self.directory / "previous.json").exists():
                raise ValueError(
                    "Latest head missing; previous metadata requires explicit recovery"
                )
            return {"schema_version": 1, "bundle_id": self.bundle["bundle_id"], "objects": {}}
        value = json.loads(path.read_text())
        if value.get("schema_version") != 1 or value.get("bundle_id") != self.bundle["bundle_id"]:
            raise ValueError("Backup head belongs to another input bundle")
        for entry in value["objects"].values():
            if not re.fullmatch(r"[0-9a-f]{64}\.zip", entry["name"]):
                raise ValueError("Unsafe backup object name")
            if entry["name"] != entry["sha256"] + ".zip":
                raise ValueError("Backup object checksum/name mismatch")
        previous = self.directory / "previous.json"
        if previous.exists():
            old = json.loads(previous.read_text())
            if old.get("bundle_id") != self.bundle["bundle_id"]:
                raise ValueError("Previous backup head belongs to another bundle")
            if not set(old["objects"]) <= set(value["objects"]):
                raise ValueError("Latest backup head would roll back completed work")
            if any(
                value["objects"][key] != entry
                for key, entry in old["objects"].items()
                if entry["kind"] == "bilstm_completed_history"
            ):
                raise ValueError("Completed backup objects changed between heads")
        return value

    def _check_head(self):
        if self._head_digest() != self.expected:
            raise ValueError("Backup head changed; stop concurrent writers")

    def _object(self, root: Path, files: list[Path], kind: str, key: str) -> dict:
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary) / "object.zip"
            write_archive(
                root,
                candidate,
                files,
                ARCHIVE_MANIFEST,
                {"kind": kind, "bundle_id": self.bundle["bundle_id"], "key": key},
            )
            info = _fingerprint(candidate)
            target = self.directory / "objects" / (info["sha256"] + ".zip")
            if not target.exists():
                fd, name = tempfile.mkstemp(prefix=".upload-", dir=target.parent)
                try:
                    with os.fdopen(fd, "wb") as sink, candidate.open("rb") as source:
                        shutil.copyfileobj(source, sink)
                        sink.flush()
                        os.fsync(sink.fileno())
                    if _fingerprint(Path(name)) != info:
                        raise ValueError("Backup transfer checksum mismatch")
                    os.replace(name, target)
                finally:
                    Path(name).unlink(missing_ok=True)
            if _fingerprint(target) != info:
                raise ValueError("Existing immutable backup object is corrupt")
        return {"name": target.name, **info, "kind": kind}

    def save(self, root: Path) -> dict:
        """Back up all new completed jobs, then atomically promote metadata."""
        root = root.resolve()
        self._check_head()
        objects = dict(self.head["objects"])
        for index in sorted((root / "results/experiments").glob("*/bilstm_variant_run.json")):
            manifest = json.loads(index.read_text())
            identity = _identity(manifest["experiment"])
            directory = index.parent / "runs" / manifest["run_id"]
            key = f"history/{identity.experiment_id}"
            previous = objects.get(key)
            info = _fingerprint(index)
            if previous:
                if previous.get("run_id") != manifest["run_id"]:
                    raise ValueError("Cannot replace an immutable completed experiment")
                if previous.get("manifest_fingerprint") == info:
                    continue
                raise ValueError("Completed experiment manifest changed")
            recorded, files = completed_history(root, directory, self.bundle)
            if manifest != recorded:
                raise ValueError("Published training index differs from history")
            entry = self._object(root, files, "bilstm_completed_history", key)
            objects[key] = {
                **entry,
                "run_id": manifest["run_id"],
                "manifest_fingerprint": info,
                "runtime": identity.to_dict()["parameters"]["context"]["runtime"],
            }
        for selection in sorted((root / "results/bilstm_variants").glob("*/*/selection.json")):
            relative = selection.relative_to(root).as_posix()
            info = _fingerprint(selection)
            key = "selection/" + relative
            if objects.get(key, {}).get("selection_fingerprint") == info:
                continue
            _validate_selection(root, selection)
            entry = self._object(root, [selection], "bilstm_validation_selection", key)
            objects[key] = {**entry, "selection_fingerprint": info}
        if objects == self.head["objects"]:
            return self.status()
        self._check_head()
        value = {"schema_version": 1, "bundle_id": self.bundle["bundle_id"], "objects": objects}
        # previous is a second complete metadata index; payload objects remain immutable.
        _durable_json(self.directory / "previous.json", self.head)
        _durable_json(self.directory / "latest.json", value)
        if json.loads((self.directory / "latest.json").read_text()) != value:
            raise ValueError("Backup head read-back mismatch")
        self.head = value
        self.expected = self._head_digest()
        return self.status()

    def status(self) -> dict:
        """Report durable completed-job and selection counts, without claiming epochs."""
        return {
            "bundle_id": self.bundle["bundle_id"],
            "backup": str(self.directory),
            "stored_bytes": sum(e["size"] for e in self.head["objects"].values()),
            "completed_jobs": sum(
                e["kind"] == "bilstm_completed_history" for e in self.head["objects"].values()
            ),
            "selections": sum(
                e["kind"] == "bilstm_validation_selection" for e in self.head["objects"].values()
            ),
        }

    def restore(self, root: Path) -> dict:
        """Verify every object, restore selections, then reconstruct published weights."""
        root = root.resolve()
        self._check_head()
        if (
            fingerprint_files([_safe(root, name) for name in self.bundle["files"]], root)
            != self.bundle["files"]
        ):
            raise ValueError("Restore target input bundle differs")
        entries = self.head["objects"]
        verified = []
        # Validate all remote bytes before creating any local artifact.
        for key, entry in entries.items():
            path = self.directory / "objects" / entry["name"]
            if _fingerprint(path) != {k: entry[k] for k in ("size", "sha256")}:
                raise ValueError("Backup object checksum mismatch")
            with verified_archive(path, ARCHIVE_MANIFEST) as (_, manifest):
                if (
                    manifest.get("bundle_id") != self.bundle["bundle_id"]
                    or manifest.get("key") != key
                    or manifest.get("kind") != entry["kind"]
                ):
                    raise ValueError("Backup object context mismatch")
                if entry["kind"] == "bilstm_validation_selection":
                    relative = key.removeprefix("selection/")
                    if not re.fullmatch(
                        r"results/bilstm_variants/[A-Za-z0-9_-]+/[0-9a-f]{64}/selection.json",
                        relative,
                    ):
                        raise ValueError("Unsafe validation selection namespace")
                    names = [relative]
                elif entry["kind"] == "bilstm_completed_history":
                    experiment_id = key.removeprefix("history/")
                    if not re.fullmatch(
                        r"[A-Za-z0-9_-]+--train--[0-9a-f]{64}", experiment_id
                    ) or not re.fullmatch(r"[A-Za-z0-9_-]+", entry["run_id"]):
                        raise ValueError("Unsafe training history namespace")
                    prefix = f"results/experiments/{experiment_id}/runs/{entry['run_id']}/"
                    names = list(manifest["files"])
                    if any(not name.startswith(prefix) for name in names):
                        raise ValueError("History backup escaped its namespace")
                else:
                    raise ValueError("Unknown training backup object")
                if set(names) != set(manifest["files"]):
                    raise ValueError("Unexpected backup inventory")
                for name in names:
                    _safe(root, name)
            verified.append((path, manifest))
        verified.sort(key=lambda pair: pair[1]["kind"] != "bilstm_validation_selection")
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary).resolve()
            for path, manifest in verified:
                extract_verified(path, ARCHIVE_MANIFEST, stage)
                (stage / ARCHIVE_MANIFEST).unlink()
            for _, manifest in verified:
                if manifest["kind"] != "bilstm_completed_history":
                    continue
                key = manifest["key"].removeprefix("history/")
                entry = entries[manifest["key"]]
                directory = stage / "results/experiments" / key / "runs" / entry["run_id"]
                history = json.loads((directory / "manifest.json").read_text())
                identity = _identity(history["experiment"])
                result = json.loads((directory / "result.json").read_text())
                expected = (
                    identity.artifact_directory(Path("models/experiments"), entry["run_id"])
                    / "model.pt"
                )
                if result["checkpoint"] != expected.as_posix():
                    raise ValueError("Unsafe published checkpoint target")
                target = _safe(stage, result["checkpoint"])
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(directory / "model.pt", target)
                completed_history(stage, directory, self.bundle)
                index = stage / "results/experiments" / key / "bilstm_variant_run.json"
                _write_json(index, history)
            for selection in (stage / "results/bilstm_variants").glob("*/*/selection.json"):
                _validate_selection(stage, selection)
            files = [p for p in stage.rglob("*") if p.is_file()]
            # Check every local conflict before promoting the first file.
            for source in files:
                target = _safe(root, source.relative_to(stage).as_posix())
                if target.exists() and (
                    not target.is_file() or _fingerprint(target) != _fingerprint(source)
                ):
                    raise ValueError("Existing local training files conflict with backup")
            for source in files:
                target = _safe(root, source.relative_to(stage).as_posix())
                if target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, name = tempfile.mkstemp(prefix=".restore-", dir=target.parent)
                os.close(fd)
                try:
                    shutil.copy2(source, name)
                    if _fingerprint(Path(name)) != _fingerprint(source):
                        raise ValueError("Restore copy checksum mismatch")
                    os.replace(name, target)
                finally:
                    Path(name).unlink(missing_ok=True)
        self._check_head()
        return self.status()
