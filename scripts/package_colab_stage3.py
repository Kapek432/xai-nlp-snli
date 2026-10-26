"""Package exact Stage 3 sources/checkpoints and export completed Colab GPU checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)
DATASETS = ("sst2", "snli", "polemo2", "cdsc_e")
FOLDERS = (
    "common",
    "data_io",
    "baselines",
    "neural",
    "explain",
    "eval",
    "api",
    "scripts",
    "tests",
    "configs",
)


def _write_archive(
    root: Path, output: Path, sources: list[Path], manifest_name: str, metadata: dict[str, object]
) -> None:
    root = root.resolve()
    files = {}
    for path in sorted(set(sources)):
        if path.is_symlink() or path.absolute() != path.resolve():
            raise ValueError(f"Refusing symlink source: {path}")
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid bundle source: {path}")
        files[path.relative_to(root).as_posix()] = path
    output.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".stage3-", suffix=".zip", dir=output.parent)
    os.close(handle)
    try:
        manifest = {"schema_version": 1, **metadata, "files": {}}
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for name, path in files.items():
                payload = path.read_bytes()
                manifest["files"][name] = {
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "size": len(payload),
                }
                archive.writestr(name, payload)
            archive.writestr(manifest_name, json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)


def build_bundle(root: Path, output: Path) -> None:
    """Package Stage 3 code and the four existing BiLSTM checkpoints, without datasets.

    Args:
        root: Local project directory.
        output: ZIP destination, normally results/large/stage3_gpu_input.zip.

    Raises:
        FileNotFoundError: If a required checkpoint or dependency metadata is missing.
        ValueError: If a source is a symlink or lies outside the project.
    """
    root = root.resolve()
    sources = [
        path
        for folder in FOLDERS
        for path in (root / folder).rglob("*")
        if path.suffix in {".py", ".yaml"} and path.is_file()
    ]
    required = [root / name for name in ("pyproject.toml", "uv.lock", "README.md")]
    required += [root / f"models/bilstm/{dataset}.pt" for dataset in DATASETS]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required Stage 3 input missing: {path}")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    _write_archive(
        root,
        output,
        [*sources, *required],
        "stage3_bundle_manifest.json",
        {
            "kind": "stage3_gpu_input",
            "datasets": list(DATASETS),
            "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
            "scope": "GPU correctness checks on existing checkpoints; no training data",
        },
    )


def _history_files(directory: Path, manifest: dict[str, object]) -> list[Path]:
    expected = {"manifest.json"}
    for prefix, field in [("source", "source_fingerprints"), ("", "outputs")]:
        fingerprints = manifest.get(field)
        if not isinstance(fingerprints, dict) or not fingerprints:
            raise ValueError(f"Run history has no {field}")
        for name, info in fingerprints.items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                raise ValueError("Unsafe run history path")
            path = directory / prefix / name
            if not path.is_file() or not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError(f"Run history file missing or outside run: {name}")
            payload = path.read_bytes()
            if (
                len(payload) != info["size"]
                or hashlib.sha256(payload).hexdigest() != info["sha256"]
            ):
                raise ValueError(f"Run history SHA-256 mismatch: {name}")
            expected.add(path.relative_to(directory).as_posix())
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError("Run history contains missing or unrecorded files")
    return [directory / name for name in sorted(expected)]


def export_results(root: Path, output: Path) -> None:
    """Export completed CUDA diagnostics and their exact run history, without checkpoints.

    Args:
        root: Extracted Stage 3 project directory in Colab.
        output: ZIP destination to download.

    Raises:
        ValueError: If CUDA tests were skipped/failed or the diagnostic run is incomplete.
        FileNotFoundError: If required result files are missing.
    """
    root = root.resolve()
    directory = root / "results/gpu_checks"
    report_path = directory / "ig_verification_cuda.json"
    manifest_path = directory / "ig_verification_cuda_run.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_id = report["run_id"]
    if (
        not isinstance(run_id, str)
        or not run_id
        or Path(run_id).name != run_id
        or run_id in {".", ".."}
        or "\\" in run_id
    ):
        raise ValueError("Invalid run ID")
    if report["device"] != "cuda" or manifest.get("status") != "completed":
        raise ValueError("A completed CUDA run is required")
    if manifest.get("run_id") != run_id or manifest.get("kind") != "ig_verification_cuda":
        raise ValueError("GPU report and manifest identities disagree")
    if report.get("compare_cpu") is not True or set(report.get("models", {})) != set(DATASETS):
        raise ValueError("GPU evidence must include all four models and CPU comparison")
    for block in report["models"].values():
        if not block.get("records") or any(
            "cpu_reference" not in record or "max_cpu_gpu_difference" not in record
            for record in block["records"]
        ):
            raise ValueError("CPU/GPU attribution evidence is incomplete")
    tests = ET.parse(directory / "cuda_tests.xml").getroot().findall(".//testcase")
    cuda_cases = [
        t for t in tests if t.get("name") == "test_cuda_eval_backward_without_enabling_dropout"
    ]
    if len(cuda_cases) != 1 or any(
        t.find(tag) is not None for t in tests for tag in ("skipped", "failure", "error")
    ):
        raise ValueError("All tests must pass, including the CUDA backward test without a skip")
    run_directory = directory / "runs" / run_id
    history = json.loads((run_directory / "manifest.json").read_text(encoding="utf-8"))
    if history != manifest:
        raise ValueError("GPU run history differs from the published manifest")
    sources = [report_path, manifest_path, directory / "cuda_tests.xml"]
    if (directory / "cuda_tests.log").is_file():
        sources.append(directory / "cuda_tests.log")
    figure = directory / "figures/ig_completeness_cuda.png"
    if not figure.is_file():
        raise FileNotFoundError("GPU completeness figure is missing")
    sources.append(figure)
    for name, canonical in [(report_path.name, report_path), (figure.name, figure)]:
        expected = manifest.get("outputs", {}).get(name, {}).get("sha256")
        if expected is None or any(
            hashlib.sha256(path.read_bytes()).hexdigest() != expected
            for path in (canonical, run_directory / name)
        ):
            raise ValueError(f"GPU output SHA-256 mismatch: {name}")
    sources += _history_files(run_directory, manifest)
    bundle_manifest = root / "stage3_bundle_manifest.json"
    if bundle_manifest.is_file():
        sources.append(bundle_manifest)
    _write_archive(
        root,
        output,
        sources,
        "stage3_gpu_output_manifest.json",
        {
            "kind": "stage3_gpu_output",
            "run_id": run_id,
            "device": "cuda",
            "test_count": len(tests),
            "cuda_backward_passed": True,
        },
    )


def main(argv: list[str] | None = None) -> None:
    """Create a local input bundle or export completed GPU results.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Export completed Colab GPU checks")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    name = "stage3_gpu_outputs.zip" if args.export else "stage3_gpu_input.zip"
    output = args.output or ROOT / "results/large" / name
    (export_results if args.export else build_bundle)(ROOT, output)
    logger.info("Stage 3 archive: %s", output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
