"""Package one dataset's own Transformer checkpoints and immutable XAI inputs."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.archives import _relative, extract_verified, verified_archive, write_archive
from common.runs import fingerprint_files
from common.tasks import get_dataset
from data_io.explain_subsets import load_explain_subsets
from data_io.transformer_splits import load_transformer_splits
from eval.explanation_runs import _checkpoint, _implementation, _marker
from eval.explanation_store import digest
from eval.xai_plan import plan_jobs, request_for
from scripts.package_colab_stage3 import FOLDERS, _history_files

INPUT_MANIFEST = "xai_evaluation_input_manifest.json"
OUTPUT_MANIFEST = "xai_evaluation_output_manifest.json"


def safe_path(root: Path, name: str) -> Path:
    """Resolve a packaged relative path, rejecting symlinks and traversal."""
    _relative(name)
    path = root / name
    if path.absolute() != path.resolve() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Packaged path contains a symlink or lies outside project")
    return path


def load_input(root: Path, *, verify_files: bool = False) -> dict:
    """Read the input binding and optionally rehash every source, dataset and weight.

    Args:
        root: Extracted project directory.
        verify_files: Check all bytes against the bundle before a new workflow stage.

    Returns:
        Original immutable input manifest.

    Raises:
        ValueError: If the manifest or current input files disagree.
    """
    root = root.resolve()
    manifest = json.loads((root / INPUT_MANIFEST).read_text())
    get_dataset(manifest["dataset_id"])
    if manifest.get("kind") != "xai_evaluation_input" or manifest.get("schema_version") != 1:
        raise ValueError("Wrong XAI input manifest")
    paths = [safe_path(root, name) for name in manifest["files"]]
    if verify_files and (
        fingerprint_files(paths, root) != manifest["files"]
        or _implementation(root) != manifest["implementation"]
    ):
        raise ValueError("Packaged XAI input SHA-256 mismatch")
    if [r["seed"] for r in manifest["checkpoints"]] != [42, 43, 44]:
        raise ValueError("Packaged checkpoint seeds are incomplete")
    for run in manifest["checkpoints"]:
        safe_path(root, run["checkpoint_path"])
        safe_path(root, run["training_manifest"])
    safe_path(root, manifest["cohort_directory"])
    return manifest


def control_directory(root: Path, manifest: dict) -> Path:
    """Return the input-bound namespace for GPU checks and phase progress."""
    return root / "results/xai_colab" / manifest["dataset_id"] / digest(manifest)


def build_bundle(root: Path, output: Path, dataset: str) -> dict:
    """Build one dataset input with three verified own checkpoints and all needed data.

    Args:
        root: Current local project containing the verified training import.
        output: New ZIP destination; original archives are never overwritten.
        dataset: Canonical dataset identifier.

    Returns:
        Complete manifest, including checkpoint hashes and cohort sizes.

    Raises:
        ValueError: If data, training proof, wrapper or inventory is inconsistent.
    """
    root = root.resolve()
    spec = get_dataset(dataset)
    config = yaml.safe_load((root / "configs/config.yaml").read_text())
    cohort = safe_path(root, str(Path(config["paths"]["explain_subsets"]) / dataset))
    full, slow, _ = load_explain_subsets(cohort)
    _, data_paths = load_transformer_splits(
        root / "data/processed" / dataset, dataset, ("train", "val", "test")
    )
    inventory = json.loads((root / "results/transformer_training_local_import.json").read_text())
    runs = inventory["datasets"][dataset]["runs"]
    if sorted(r["seed"] for r in runs) != [42, 43, 44]:
        raise ValueError("Input requires all three recorded training seeds")
    paths = [
        p
        for folder in FOLDERS
        for p in (root / folder).rglob("*")
        if p.is_file() and p.suffix in {".py", ".yaml"}
    ]
    paths += [root / name for name in ("pyproject.toml", "uv.lock", "README.md")]
    paths += data_paths + [
        cohort / name
        for name in ("manifest.json", "test_explain.parquet", "test_explain_slow.parquet")
    ]
    metadata = {
        "kind": "xai_evaluation_input",
        "dataset_id": dataset,
        "cohort_directory": cohort.relative_to(root).as_posix(),
        "cohort_sizes": {"full": len(full), "slow": len(slow)},
        "checkpoints": [],
        "implementation": _implementation(root),
        "protocol_id": config["experiment_protocol"]["id"],
    }
    for run in sorted(runs, key=lambda r: r["seed"]):
        history = safe_path(root, run["history_directory"])
        manifest_path = history / "manifest.json"
        training = json.loads(manifest_path.read_text())
        if (
            training.get("kind") != "transformer_train"
            or training.get("status") != "completed"
            or training.get("seed") != run["seed"]
            or training.get("run_id") != run["run_id"]
        ):
            raise ValueError("Training seed/run inventory differs from completed history")
        paths += _history_files(history, training)
        index = history.parent.parent / "transformer_train_run.json"
        if json.loads(index.read_text()) != training:
            raise ValueError("Training index differs from history")
        paths.append(index)
        checkpoint = safe_path(root, run["checkpoint_path"])
        if checkpoint != history / "checkpoint":
            raise ValueError("Checkpoint is outside its immutable training history")
        wrapper = json.loads((checkpoint / "xai_wrapper.json").read_text())
        if (
            wrapper.get("checkpoint_role") != "fine_tuned"
            or wrapper.get("run_id") != run["run_id"]
            or wrapper.get("dataset_id") != dataset
            or wrapper.get("label_names") != {str(k): v for k, v in spec.label_names.items()}
        ):
            raise ValueError("Checkpoint is not a matching own fine-tuning")
        request = request_for(
            root,
            {
                "dataset_id": dataset,
                "cohort_directory": metadata["cohort_directory"],
                "checkpoints": [
                    {
                        "seed": run["seed"],
                        "checkpoint_path": run["checkpoint_path"],
                        "training_manifest": str(manifest_path.relative_to(root)),
                    }
                ],
            },
            next(t for t in plan_jobs(dataset, "all") if t["training_seed"] == run["seed"]),
        )
        marker = _marker(request)
        if "mask_token" in metadata and metadata["mask_token"] != marker:
            raise ValueError("Checkpoint tokenizers have different masks")
        metadata["mask_token"] = marker
        _, _, checkpoint_hash, _, _ = _checkpoint(request)
        weight = fingerprint_files([checkpoint / "model.safetensors"], checkpoint)[
            "model.safetensors"
        ]
        if weight != run["weights"]:
            raise ValueError("Weight SHA-256 differs from verified import inventory")
        for name, info in training.get("inputs", {}).items():
            path = safe_path(root, name)
            if fingerprint_files([path], root)[name] != info:
                raise ValueError("Original training input SHA-256 mismatch")
            paths.append(path)
        metadata["checkpoints"].append(
            {
                "seed": run["seed"],
                "run_id": run["run_id"],
                "checkpoint_path": run["checkpoint_path"],
                "training_manifest": manifest_path.relative_to(root).as_posix(),
                "checkpoint_sha256": checkpoint_hash,
            }
        )
    prior = root / "results/transformer_training" / dataset
    if prior.exists():
        paths += [p for p in prior.rglob("*") if p.is_file()]
    return write_archive(root, output, paths, INPUT_MANIFEST, metadata)


def _write_export(root, output, paths, metadata, replace_output):
    output = Path(output)
    if not output.exists() or not replace_output:
        return write_archive(root, output, paths, OUTPUT_MANIFEST, metadata)
    with verified_archive(output, OUTPUT_MANIFEST) as (_, previous):
        if (
            previous.get("kind") != "xai_evaluation_output"
            or previous.get("input_id") != metadata["input_id"]
        ):
            raise ValueError("Only matching derived XAI outputs can be replaced")
        if previous.get("complete") and not metadata["complete"]:
            raise ValueError("Cannot replace completed output with partial progress")
    temporary = output.with_name(f".xai-export-{uuid4().hex}.zip")
    try:
        result = write_archive(root, temporary, paths, OUTPUT_MANIFEST, metadata)
        os.replace(temporary, output)
        return result
    finally:
        temporary.unlink(missing_ok=True)


def export_results(
    root: Path, output: Path, *, allow_partial: bool = False, replace_output: bool = False
) -> dict:
    """Export validated completed/partial XAI work without duplicating input weights."""
    from eval.explanation_store import job_lock
    from eval.xai_colab import collect_progress, completion_state

    root = root.resolve()
    manifest = load_input(root, verify_files=True)
    progress = collect_progress(root, manifest)
    status = completion_state(root, manifest, progress)
    if not status["complete"] and not allow_partial:
        raise ValueError("XAI evaluation is unfinished; all 39 jobs and CUDA pilot must complete")
    paths = []
    control = control_directory(root, manifest)
    if control.exists():
        paths += [p for p in control.rglob("*") if p.is_file() and not p.name.startswith(".")]
    # Notebook exports after stopping the worker; fail if a job still owns its lock.
    from contextlib import ExitStack

    with ExitStack() as stack:
        for item in progress:
            namespace = item["namespace"]
            stack.enter_context(job_lock(namespace))
            paths += [p for p in namespace.rglob("*") if p.is_file() and not p.name.startswith(".")]
        # Validate again while the job locks are held.
        progress = collect_progress(root, manifest)
        status = completion_state(root, manifest, progress)
        if not status["complete"] and not allow_partial:
            raise ValueError("XAI evaluation is unfinished")
        return _write_export(
            root,
            output,
            paths,
            {
                "kind": "xai_evaluation_output",
                "dataset_id": manifest["dataset_id"],
                "input_id": digest(manifest),
                "job_ids": [p["namespace"].name for p in progress],
                **status,
            },
            replace_output,
        )


def restore_results(root: Path, archive: Path) -> dict:
    """Restore only input-bound progress/control files; code and weights cannot be replaced."""
    root = root.resolve()
    manifest = load_input(root, verify_files=True)
    with verified_archive(archive, OUTPUT_MANIFEST) as (z, output):
        if (
            output.get("kind") != "xai_evaluation_output"
            or output.get("input_id") != digest(manifest)
            or output.get("dataset_id") != manifest["dataset_id"]
        ):
            raise ValueError("Restore requires an identical XAI input bundle")
        ids = output.get("job_ids", [])
        if len(ids) != len(set(ids)) or any(
            not isinstance(i, str)
            or not re.fullmatch(re.escape(manifest["protocol_id"]) + r"--xai--[0-9a-f]{64}", i)
            for i in ids
        ):
            raise ValueError("Unsafe restore job namespace")
        prefix = control_directory(root, manifest).relative_to(root).as_posix() + "/"

        def allowed(name):
            if name == OUTPUT_MANIFEST:
                return True
            if name.startswith(prefix):
                return True
            return any(name.startswith(f"results/experiments/{i}/") for i in ids)

        if any(not allowed(n) for n in output["files"]):
            raise ValueError("Unexpected restore path")
        # Validate every state definition before making any filesystem changes.
        from eval.xai_colab import definition_task

        for i in ids:
            state = json.loads(z.read(f"results/experiments/{i}/progress/state.json"))
            definition_task(root, manifest, state["definition"])
            if state["definition"]["experiment_id"] != i:
                raise ValueError("Restore namespace differs from its identity")
    from eval.xai_colab import collect_progress, completion_state

    with tempfile.TemporaryDirectory(prefix="xai-restore-validation-") as staging:
        stage = Path(staging)
        extract_verified(archive, OUTPUT_MANIFEST, stage, allowed=allowed)
        progress = collect_progress(stage, manifest)
        if {p["namespace"].name for p in progress} != set(ids):
            raise ValueError("Restore progress inventory differs from declared jobs")
        status = completion_state(stage, manifest, progress)
        if any(output.get(key) != value for key, value in status.items()):
            raise ValueError("Restore completion status differs from verified histories")
    extract_verified(archive, OUTPUT_MANIFEST, root, allowed=allowed)
    collect_progress(root, manifest)
    return output


def main(argv=None):
    """Build one fresh local input archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--replace-output", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.restore:
        restore_results(ROOT, args.restore)
        return
    if args.export:
        dataset = load_input(ROOT)["dataset_id"]
        output = args.output or Path("/content") / f"{dataset}_xai_outputs.zip"
        export_results(
            ROOT, output, allow_partial=args.allow_partial, replace_output=args.replace_output
        )
    else:
        if not args.dataset:
            parser.error("--dataset is required to build inputs")
        output = args.output or ROOT / "results/large" / f"{args.dataset}_xai_input.zip"
        build_bundle(ROOT, output, args.dataset)
    print(output)


if __name__ == "__main__":
    main()
