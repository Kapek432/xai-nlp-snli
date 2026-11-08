"""Versioned experiment artifacts and provenance; canonical files are published on success."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from common.experiments import ExperimentIdentity


def _key(path: Path, root: Path) -> str:
    return (
        str(path.resolve().relative_to(root.resolve()))
        if path.resolve().is_relative_to(root.resolve())
        else str(path.resolve())
    )


def fingerprint_files(paths: list[Path], root: Path) -> dict[str, dict[str, Any]]:
    """Compute SHA-256 fingerprints of the exact input files.

    Args:
        paths: Files to hash; repeated paths are processed once.
        root: Base directory for project-relative fingerprint keys.

    Returns:
        File keys mapped to SHA-256 digests and sizes in bytes.

    Raises:
        FileNotFoundError: If an input file does not exist.
    """
    fingerprints = {}
    for path in sorted(set(paths)):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        fingerprints[_key(path, root)] = {"sha256": digest.hexdigest(), "size": path.stat().st_size}
    return fingerprints


def tuning_matches_data(payload: dict[str, Any], paths: list[Path], root: Path) -> bool:
    """Check whether tuning results refer to the current training data.

    Args:
        payload: Tuning report containing recorded data fingerprints.
        paths: Current training and validation files.
        root: Base directory used to construct fingerprint keys.

    Returns:
        True when nonempty recorded fingerprints match every current input.
    """
    recorded = payload.get("data_fingerprints")
    current = fingerprint_files(paths, root)
    return (
        bool(recorded)
        and bool(current)
        and all(recorded.get(name) == info for name, info in current.items())
    )


def training_data_paths(processed: Path, tasks: tuple[str, ...] = ("sst2", "snli")) -> list[Path]:
    """List training and validation paths for the requested datasets.

    Args:
        processed: Directory containing prepared dataset subdirectories.
        tasks: Dataset identifiers to include.

    Returns:
        Paths to train.parquet and val.parquet for each dataset.
    """
    return [processed / task / f"{split}.parquet" for task in tasks for split in ("train", "val")]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def config_for_manifest(config: dict[str, Any], root: Path) -> dict[str, Any]:
    """Copy configuration with project-relative paths for the run manifest.

    Args:
        config: Loaded configuration; the original mapping is not modified.
        root: Project directory used to relativize paths.

    Returns:
        Deep copy with paths inside the project stored relative to root.
    """
    payload = copy.deepcopy(config)
    paths = payload.get("paths")
    if not isinstance(paths, dict):
        return payload
    root = root.resolve()
    relative: dict[str, str] = {}
    for key, value in paths.items():
        path = Path(str(value))
        resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
        relative[key] = (
            str(resolved.relative_to(root)) if resolved.is_relative_to(root) else str(path)
        )
    payload["paths"] = relative
    return payload


def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class ExperimentRun:
    """Save each run independently, including failures, and publish only successful output."""

    def __init__(
        self,
        project_root: Path,
        results_dir: Path,
        kind: str,
        config: dict[str, Any],
        inputs: list[Path],
        *,
        experiment: ExperimentIdentity | None = None,
    ) -> None:
        """Create a run directory and record its inputs, configuration and sources.

        Args:
            project_root: Repository root used to locate source files.
            results_dir: Directory under which the run history is created.
            kind: Run category included in its identifier.
            config: Configuration containing the experiment seed and settings.
            inputs: Files whose fingerprints define the run inputs.
            experiment: Optional variant/seed/phase definition, independent of execution ID.
        """
        if experiment is not None and config["seed"] != experiment.training_seed:
            raise ValueError("Run seed must match the experiment training seed")
        self.root = project_root.resolve()
        self.experiment = experiment
        self.results_dir = (
            results_dir / "experiments" / experiment.experiment_id
            if experiment is not None
            else results_dir
        )
        self.kind = kind
        self.inputs = inputs
        self.run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{kind}-{uuid4().hex[:8]}"
        self.directory = self.results_dir / "runs" / self.run_id
        self.directory.mkdir(parents=True)
        self._publication: dict[Path, Path] = {}
        versions = {"python": platform.python_version()}
        for package in ("torch", "numpy", "pandas", "scikit-learn", "datasets", "transformers"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        sources = list(self.root.glob("*.py"))
        sources += [p for p in self.root.glob("*.toml")]
        sources += [p for p in self.root.glob("*.lock")]
        for folder in (
            "common",
            "data_io",
            "neural",
            "baselines",
            "scripts",
            "configs",
            "api",
            "explain",
            "eval",
            "web/src",
        ):
            sources += [
                p
                for p in (self.root / folder).rglob("*")
                if p.is_file() and p.suffix in {".py", ".ts", ".tsx", ".yaml", ".css"}
            ]
        for relative in ("web/package.json", "web/package-lock.json"):
            if (self.root / relative).exists():
                sources.append(self.root / relative)
        self.manifest = {
            "run_id": self.run_id,
            "kind": kind,
            "status": "running",
            "started_at": datetime.now(UTC).isoformat(),
            "seed": config["seed"],
            "config": config_for_manifest(config, self.root),
            "versions": versions,
            "git_revision": _git(self.root, "rev-parse", "HEAD"),
            "git_status": _git(self.root, "status", "--porcelain", "--", "."),
            "inputs": fingerprint_files(inputs, self.root),
            "source_fingerprints": fingerprint_files(sources, self.root),
        }
        if experiment is not None:
            self.manifest["experiment"] = experiment.to_dict()
        for source in sources:
            destination = self.directory / "source" / source.relative_to(self.root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        _write_json(self.directory / "manifest.json", self.manifest)

    def __enter__(self) -> ExperimentRun:
        return self

    def _check_inputs(self) -> None:
        if fingerprint_files(self.inputs, self.root) != self.manifest["inputs"]:
            raise ValueError("Experiment inputs changed during the run; output was not published")

    def publish(self, artifacts: dict[Path, Path]) -> None:
        """Queue run artifacts for publication after a successful context exit.

        Args:
            artifacts: Mapping from files inside this run to canonical destination paths.

        Raises:
            ValueError: If inputs changed or an artifact is outside the run directory.
            FileNotFoundError: If a queued artifact does not exist.
        """
        self._check_inputs()
        for source in artifacts:
            if not source.resolve().is_relative_to(self.directory.resolve()):
                raise ValueError("Published artifacts must belong to this run")
            if not source.is_file():
                raise FileNotFoundError(source)
        if self.experiment is not None:
            namespaces = (
                self.results_dir.resolve(),
                self.experiment.artifact_directory(
                    self.root / "models/experiments", self.run_id
                ).resolve(),
            )
            if any(
                not any(target.resolve().is_relative_to(base) for base in namespaces)
                for target in artifacts.values()
            ):
                raise ValueError("Experiment publication must remain in its artifact namespace")
        self._publication.update(artifacts)

    def _publish(self) -> None:
        # Stage everything first; restore previous canonical files on a publication error.
        staged: dict[Path, tuple[Path, Path | None]] = {}
        replaced: list[Path] = []
        try:
            for source, target in self._publication.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(f".{target.name}.{self.run_id}.tmp")
                backup = (
                    target.with_name(f".{target.name}.{self.run_id}.bak")
                    if target.exists()
                    else None
                )
                staged[target] = (temporary, backup)
                shutil.copy2(source, temporary)
                if backup is not None:
                    shutil.copy2(target, backup)
            for target, (temporary, _) in staged.items():
                os.replace(temporary, target)
                replaced.append(target)
            _write_json(self.results_dir / f"{self.kind}_run.json", self.manifest)
        except BaseException:
            for target in reversed(replaced):
                backup = staged[target][1]
                if backup is not None:
                    shutil.copy2(backup, target)
                else:
                    target.unlink(missing_ok=True)
            raise
        finally:
            for temporary, backup in staged.values():
                temporary.unlink(missing_ok=True)
                if backup is not None:
                    backup.unlink(missing_ok=True)

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        try:
            if exc_value is not None:
                raise exc_value
            self._check_inputs()
            if not self._publication:
                raise ValueError("No artifacts queued for publication")
            self.manifest["outputs"] = fingerprint_files(list(self._publication), self.directory)
            self.manifest["published_paths"] = {
                _key(source, self.directory): _key(target, self.root)
                for source, target in self._publication.items()
            }
            self.manifest["status"] = "completed"
            self.manifest["finished_at"] = datetime.now(UTC).isoformat()
            # Finalize history before publishing any canonical files. No fallible
            # metadata write may run after _publish has discarded its rollback copies.
            _write_json(self.directory / "manifest.json", self.manifest)
            self._publish()
        except BaseException as error:
            self.manifest["status"] = "failed"
            self.manifest["error"] = str(error)
            self.manifest["finished_at"] = datetime.now(UTC).isoformat()
            try:
                _write_json(self.directory / "manifest.json", self.manifest)
            except OSError as manifest_error:
                error.add_note(f"Could not save failure manifest: {manifest_error}")
            raise
        return False
