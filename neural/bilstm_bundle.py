"""Portable verified BiLSTM inputs: primary data, compact vectors and code."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from common.archives import write_archive
from common.runs import fingerprint_files
from common.tasks import get_dataset
from data_io.transformer_splits import load_transformer_splits

MANIFEST = "bilstm_training_input_manifest.json"


def pilot_jobs(datasets: list[str]) -> list[dict[str, str]]:
    """Enumerate applicable dataset/embedding/A-B pilot cases without replicas."""
    if not datasets or len(datasets) != len(set(datasets)):
        raise ValueError("Unique nonempty dataset list required")
    jobs = []
    for name in datasets:
        spec = get_dataset(name)
        for architecture in ["a", "b"] if spec.task_type == "nli" else ["text"]:
            for embedding in (
                ["scratch", "glove", "fasttext"]
                if spec.language == "en"
                else ["scratch", "fasttext"]
            ):
                jobs.append(dict(dataset=name, architecture=architecture, embedding=embedding))
    return jobs


def _identity(files: dict) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def verify_input(root: Path) -> dict:
    """Check exact bundled file bytes; outputs outside the inventory may be added."""
    root = root.resolve()
    manifest = json.loads((root / MANIFEST).read_text())
    if manifest.get("kind") != "bilstm_training_input" or manifest.get("schema_version") != 1:
        raise ValueError("Invalid BiLSTM input manifest")
    files = manifest["files"]
    if manifest.get("pilot_jobs") != pilot_jobs(manifest["datasets"]):
        raise ValueError("Invalid pilot matrix")
    for name in files:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError("Unsafe bundled input path")
        if not (root / path).resolve().is_relative_to(root):
            raise ValueError("Input escaped bundle root")
    if fingerprint_files([root / name for name in files], root) != files:
        raise ValueError("Bundled input SHA-256 mismatch")
    if manifest.get("bundle_id") != _identity(files):
        raise ValueError("Bundle identity mismatch")
    return manifest


def build_input(root: Path, output: Path, datasets: list[str]) -> dict:
    """Create a fresh ZIP, rewriting only staged paths and preserving upstream proof."""
    root = root.resolve()
    jobs = pilot_jobs(datasets)
    original = []
    for folder in ("common", "data_io", "neural", "baselines", "explain", "eval", "api", "scripts"):
        original.extend((root / folder).rglob("*.py"))
    original += [
        root / name
        for name in ("pyproject.toml", "uv.lock", "README.md", "configs/bilstm_variants.yaml")
    ]
    for dataset in datasets:
        _, paths = load_transformer_splits(
            root / "data/processed" / dataset, dataset, ("train", "val", "test")
        )
        original.extend(paths)
    if any(p.is_symlink() or not p.resolve().is_relative_to(root) for p in original):
        raise ValueError("Source symlinks/outside paths are forbidden")
    original_before = fingerprint_files(original, root)
    with tempfile.TemporaryDirectory() as directory:
        stage = Path(directory).resolve()
        for source in original:
            target = stage / source.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        source_ids = sorted(
            {
                f"{j['embedding']}_{get_dataset(j['dataset']).language}_300"
                for j in jobs
                if j["embedding"] != "scratch"
            }
        )
        proof_fingerprints = {}
        for name in source_ids:
            path = root / "results" / f"{name}_preparation.json"
            report = json.loads(path.read_text())
            recorded = report.get("source_fingerprints", {})
            if not recorded or any(
                original_before.get(key) != value for key, value in recorded.items()
            ):
                raise ValueError("Source preparation implementation differs")
            metadata_path = Path(report["source_manifest"])
            if not metadata_path.resolve().is_relative_to(root / "results/large/embedding_sources"):
                raise ValueError("Source manifest escaped expected directory")
            metadata = json.loads(metadata_path.read_text())
            compact = Path(metadata["path"])
            if not compact.resolve().is_relative_to(root / "data/large/embeddings/compact"):
                raise ValueError("Compact source escaped expected directory")
            expected = report["extraction"]["derived_fingerprint"]
            proof_fingerprints.update(fingerprint_files([path, metadata_path, compact], root))
            if fingerprint_files([compact], compact.parent)[compact.name] != expected:
                raise ValueError("Compact vector checksum mismatch")
            if metadata["sha256"] != expected["sha256"]:
                raise ValueError("Source manifest checksum differs")
            import yaml

            settings = yaml.safe_load((root / "configs/bilstm_variants.yaml").read_text())
            if report["min_freq"] != settings["bilstm_variants"]["defaults"]["min_freq"]:
                raise ValueError("Compact source min_freq differs from training protocol")
            for dataset in datasets:
                if get_dataset(dataset).language != metadata["language"]:
                    continue
                for filename in ("summary.json", "train.parquet", "val.parquet"):
                    key = f"data/processed/{dataset}/{filename}"
                    if report["data_fingerprints"].get(key) != original_before[key]:
                        raise ValueError("Source preparation data differs")
            relative = f"resources/embeddings/{name}.vec"
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(compact, target)
            portable = {**metadata, "path": relative}
            (stage / f"resources/embeddings/{name}.json").write_text(
                json.dumps(portable, indent=2) + "\n"
            )
            proof = {
                "source_id": name,
                "upstream": report["upstream"],
                "archive_sha256": report["extraction"]["archive_fingerprint"]["sha256"],
                "uncompressed_sha256": report["extraction"]["uncompressed_sha256"],
                "compact_fingerprint": expected,
                "min_freq": report["min_freq"],
                "data_fingerprints": report["data_fingerprints"],
                "filter": report["extraction"]["filter"],
            }
            (stage / f"resources/embeddings/{name}_provenance.json").write_text(
                json.dumps(proof, indent=2) + "\n"
            )
        readiness_path = root / "results/bilstm_cuda_pilot_import_verification.json"
        if readiness_path.exists():
            readiness = json.loads(readiness_path.read_text())
            ready_jobs = [job for job in readiness.get("jobs", []) if job["dataset"] in datasets]
            staged_fingerprints = fingerprint_files(
                [p for p in stage.rglob("*") if p.is_file()], stage
            )
            if (
                readiness.get("complete") is not True
                or readiness.get("cuda_validated") is not True
                or sorted(
                    (
                        {key: job[key] for key in ("dataset", "architecture", "embedding")}
                        for job in ready_jobs
                    ),
                    key=str,
                )
                != sorted(jobs, key=str)
                or any(
                    staged_fingerprints.get(name) != info
                    for job in ready_jobs
                    for name, info in job["input_fingerprints"].items()
                )
            ):
                raise ValueError(
                    "Imported CUDA readiness no longer matches bundled model/data inputs"
                )
            proof = {
                "complete": True,
                "cuda_validated": True,
                "reference_bundle_id": readiness["bundle_id"],
                "jobs": ready_jobs,
                "scope": "compatible model/data/gradient code; training controller added later",
            }
            path = stage / "resources/bilstm_cuda_readiness.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(proof, indent=2) + "\n")
        staged = [p for p in stage.rglob("*") if p.is_file()]
        files = fingerprint_files(staged, stage)
        result = write_archive(
            stage,
            output,
            staged,
            MANIFEST,
            {
                "kind": "bilstm_training_input",
                "datasets": datasets,
                "pilot_jobs": jobs,
                "bundle_id": _identity(files),
                "scope": "primary train/val/test; pilot uses train; test only for final evaluation",
                "excluded": ["existing checkpoints", "old results", "full embedding archives"],
            },
        )
    if fingerprint_files([root / key for key in proof_fingerprints], root) != proof_fingerprints:
        raise ValueError("Embedding proof changed during packaging")
    if fingerprint_files(original, root) != original_before:
        raise ValueError("Input sources changed during packaging")
    return result


def export_pilot(root: Path, output: Path, device: str) -> dict:
    """Export only exact-context pilot jobs, retaining explicit partial/CPU status."""
    if device not in {"cpu", "cuda"}:
        raise ValueError("Unknown pilot device")
    root = root.resolve()
    bundle = verify_input(root)
    directory = root / "results/bilstm_gpu_pilot" / bundle["bundle_id"]
    paths, found = [], []
    for job in bundle["pilot_jobs"]:
        filename = "--".join(job[key] for key in ("dataset", "architecture", "embedding"))
        path = directory / f"{filename}--{device}.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        if (
            any(result.get(key) != value for key, value in job.items())
            or result.get("bundle_id") != bundle["bundle_id"]
            or result.get("device") != device
            or result.get("cuda_validated") != (device == "cuda")
        ):
            raise ValueError("Foreign or mislabeled pilot result")
        fingerprints = result["input_fingerprints"]
        if not fingerprints or any(
            bundle["files"].get(key) != info for key, info in fingerprints.items()
        ):
            raise ValueError("Pilot inputs differ from bundle")
        paths.append(path)
        found.append(job)
    if not paths:
        raise ValueError("No completed pilot jobs to export")
    complete = len(found) == len(bundle["pilot_jobs"])
    return write_archive(
        root,
        output,
        paths,
        "bilstm_pilot_output_manifest.json",
        {
            "kind": "bilstm_pilot_output",
            "bundle_id": bundle["bundle_id"],
            "device": device,
            "complete": complete,
            "cuda_validated": complete and device == "cuda",
            "completed_jobs": found,
            "expected_jobs": bundle["pilot_jobs"],
            "scope": "bounded cost/gradient pilot; no training checkpoints or quality metrics",
        },
    )
