"""Package primary training data and export hash-verified transformer run histories."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.tasks import DATASETS, get_dataset
from data_io.transformer_splits import load_transformer_splits
from neural.transformer_experiments import tuning_grid
from scripts.package_colab_stage3 import FOLDERS, _history_files, _write_archive

logger = logging.getLogger(__name__)


def build_bundle(root: Path, output: Path) -> None:
    """Package code and four primary datasets, excluding existing model checkpoints.

    Args:
        root: Current project directory with prepared data.
        output: Input ZIP destination.
    """
    root = root.resolve()
    sources = [
        p
        for folder in FOLDERS
        for p in (root / folder).rglob("*")
        if p.is_file() and p.suffix in {".py", ".yaml"}
    ]
    sources += [root / name for name in ("pyproject.toml", "uv.lock", "README.md")]
    for dataset in DATASETS:
        _, paths = load_transformer_splits(
            root / "data/processed" / dataset, dataset, ("train", "val", "test")
        )
        sources += paths
    _write_archive(
        root,
        output,
        sources,
        "transformer_training_bundle_manifest.json",
        {
            "kind": "transformer_training_input",
            "datasets": list(DATASETS),
            "scope": "Pinned encoder fine-tuning; primary data only; no existing model weights",
        },
    )


def _path(root: Path, value: str) -> Path:
    path = Path(value)
    path = path if path.is_absolute() else root / path
    if not path.resolve().is_relative_to((root / "results").resolve()):
        raise ValueError("Unsafe training result path")
    return path


def _history(
    root: Path, value: str, kind: str, bundle: dict[str, Any]
) -> tuple[dict[str, Any], list[Path]]:
    directory = _path(root, value)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("status") != "completed" or manifest.get("kind") != kind:
        raise ValueError("Training history is incomplete or of the wrong kind")
    files = _history_files(directory, manifest)
    if kind != "transformer_selection":
        index = directory.parent.parent / f"{kind}_run.json"
        if json.loads(index.read_text()) != manifest:
            raise ValueError("Completed experiment index differs from its history")
        files.append(index)
    for name, info in manifest["source_fingerprints"].items():
        if bundle["files"].get(name) != info:
            raise ValueError(f"Training source differs from input bundle: {name}")
    for name, info in manifest.get("inputs", {}).items():
        path = Path(name) if Path(name).is_absolute() else root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError("Training input lies outside bundled project")
        payload = path.read_bytes()
        if len(payload) != info["size"] or hashlib.sha256(payload).hexdigest() != info["sha256"]:
            raise ValueError(f"Training input SHA-256 mismatch: {name}")
    filename = "selection.json" if kind == "transformer_selection" else "result.json"
    result = json.loads((directory / filename).read_text())
    if result["run_id"] != manifest["run_id"]:
        raise ValueError("Training result and manifest disagree")
    return result, files


def _real_cuda(result: dict[str, Any], dataset: str, source: dict[str, str]) -> None:
    if result.get("dataset_id") != dataset or result.get("device") != "cuda":
        raise ValueError("Export requires a real CUDA result for the selected dataset")
    context = result.get("context", {})
    if context.get("factory") != "pretrained" or context.get("source") != source:
        raise ValueError("Synthetic or mismatched model sources cannot become training results")


def _selection(
    root: Path, directory: Path, dataset: str, bundle: dict, config: dict
) -> tuple[dict, list[Path]]:
    selection = json.loads((directory / "selection.json").read_text())
    original, files = _history(
        root, selection["history_directory"], "transformer_selection", bundle
    )
    if (
        original != selection
        or selection.get("selection_split") != "val"
        or selection.get("dataset_id") != dataset
    ):
        raise ValueError("Validation selection report mismatch")
    grid = tuning_grid(config, dataset)
    if len(selection["trials"]) != len(grid):
        raise ValueError("Validation grid is incomplete")
    source = config["transformer"]["sources"][get_dataset(dataset).language]
    for trial, parameters in zip(selection["trials"], grid, strict=True):
        actual, paths = _history(
            root, trial["history_directory"], "transformer_tuning_trial", bundle
        )
        if (
            trial != actual
            or trial["hyperparameters"] != parameters
            or trial["seed"] != config["transformer"]["tuning"]["seed"]
        ):
            raise ValueError("Tuning trial does not match its declared search candidate")
        _real_cuda(actual, dataset, source)
        if actual["fit"]["selection_split"] != "val":
            raise ValueError("Tuning selection must use validation only")
        files += paths
    metric = grid[0]["selection_metric"]
    best = max(
        range(len(grid)), key=lambda i: selection["trials"][i]["fit"]["best_validation"][metric]
    )
    if selection["best_trial"] != best or selection["selected_hyperparameters"] != grid[best]:
        raise ValueError("Validation winner does not match trial scores")
    return selection, files


def _partial_tuning(root: Path, directory: Path, dataset: str, bundle: dict, config: dict):
    path = directory / "tuning_progress.json"
    progress = json.loads(path.read_text())
    grid = tuning_grid(config, dataset)
    trials = progress["trials"]
    if (
        progress.get("dataset_id") != dataset
        or progress.get("selection_split") != "val"
        or progress.get("grid") != grid
        or not 0 < len(trials) <= len(grid)
    ):
        raise ValueError("Invalid partial tuning protocol")
    source = config["transformer"]["sources"][get_dataset(dataset).language]
    files = [path]
    for trial, parameters in zip(trials, grid, strict=False):
        actual, paths = _history(
            root, trial["history_directory"], "transformer_tuning_trial", bundle
        )
        if (
            trial != actual
            or trial["hyperparameters"] != parameters
            or trial["seed"] != config["transformer"]["tuning"]["seed"]
            or trial["fit"]["selection_split"] != "val"
        ):
            raise ValueError("Partial tuning trial differs from declared candidate")
        _real_cuda(actual, dataset, source)
        files += paths
    return files, len(trials)


def _final(
    root: Path, entry: dict, seed: int, dataset: str, selection: dict, bundle: dict, config: dict
) -> list[Path]:
    result, files = _history(root, entry["history_directory"], "transformer_train", bundle)
    if any(result.get(key) != value for key, value in entry.items()):
        raise ValueError("Final checkpoint index differs from its completed history")
    source = config["transformer"]["sources"][get_dataset(dataset).language]
    _real_cuda(result, dataset, source)
    if result["seed"] != seed or result["selection_run_id"] != selection["run_id"]:
        raise ValueError("Final run uses the wrong seed or validation selection")
    expected = {
        **selection["selected_hyperparameters"],
        "epochs": config["transformer"]["defaults"]["epochs"],
        "patience": config["transformer"]["defaults"]["patience"],
    }
    if result["hyperparameters"] != expected or result["fit"]["selection_split"] != "val":
        raise ValueError("Final training settings differ from selected protocol")
    checkpoint = _path(root, result["checkpoint_path"])
    if checkpoint != _path(root, result["history_directory"]) / "checkpoint":
        raise ValueError("Checkpoint lies outside its immutable run")
    if not (checkpoint / "model.safetensors").is_file():
        raise ValueError("Final weights are missing")
    wrapper = json.loads((checkpoint / "xai_wrapper.json").read_text())
    if wrapper.get("checkpoint_role") != "fine_tuned" or wrapper.get("run_id") != result["run_id"]:
        raise ValueError("Checkpoint is not the completed project fine-tuning")
    labels = {str(k): v for k, v in get_dataset(dataset).label_names.items()}
    if wrapper.get("dataset_id") != dataset or wrapper.get("label_names") != labels:
        raise ValueError("Checkpoint label schema mismatch")
    if (
        wrapper.get("model_source") != source["repo_id"]
        or wrapper.get("source_revision") != source["revision"]
    ):
        raise ValueError("Checkpoint initialization revision mismatch")
    if set(result.get("metrics", {})) != {"train", "val", "test"}:
        raise ValueError("Final evaluation is incomplete")
    for split in ("train", "val", "test"):
        count = len(
            pd.read_parquet(
                root / "data/processed" / dataset / f"{split}.parquet", columns=["label"]
            )
        )
        if result["metrics"][split]["n"] != count:
            raise ValueError("Final metrics do not cover the full prepared split")
    return files


def export_results(
    root: Path, output: Path, dataset_id: str, *, allow_partial: bool = False
) -> None:
    """Export complete training or explicitly labeled partial progress after CUDA checks.

    Args:
        root: Colab project containing original input data and completed histories.
        output: ZIP download destination.
        dataset_id: Dataset whose selection and final seeds should be included.
        allow_partial: Allow exporting completed tuning/training without all three final seeds.

    Raises:
        ValueError: If integrity, CUDA, validation selection or checkpoint checks fail.
    """
    root = root.resolve()
    get_dataset(dataset_id)
    input_path = root / "transformer_training_bundle_manifest.json"
    bundle = json.loads(input_path.read_text())
    config = yaml.safe_load((root / "configs/config.yaml").read_text())
    if bundle.get("kind") != "transformer_training_input":
        raise ValueError("Wrong training input bundle")
    for name, info in bundle["files"].items():
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError("Unsafe input manifest path")
        payload = path.read_bytes()
        if len(payload) != info["size"] or hashlib.sha256(payload).hexdigest() != info["sha256"]:
            raise ValueError(f"Input bundle SHA-256 mismatch: {name}")
    validation = root / "results/transformer_training/validation"
    tests = ET.parse(validation / "cuda_tests.xml").getroot().findall(".//testcase")
    required = {f"test_cuda_training_smoke[{d}]" for d in ("sst2", "polemo2")}
    if not required <= {t.get("name") for t in tests} or any(
        t.find(tag) is not None for t in tests for tag in ("skipped", "failure", "error")
    ):
        raise ValueError("CUDA training tests must pass without failures or skips")
    directory = root / "results/transformer_training" / dataset_id
    selection_path = directory / "selection.json"
    progress_path = directory / "tuning_progress.json"
    selection_current = selection_path.exists()
    if selection_current and progress_path.exists():
        prior = json.loads(selection_path.read_text())
        progress = json.loads(progress_path.read_text())
        current_ids = [trial["run_id"] for trial in progress["trials"]]
        selected_ids = [trial["run_id"] for trial in prior["trials"]]
        selection_current = current_ids == selected_ids[: len(current_ids)]
    if not selection_current:
        if not allow_partial:
            raise ValueError("Tuning is unfinished; use --allow-partial to save completed trials")
        files, count = _partial_tuning(root, directory, dataset_id, bundle, config)
        files += [input_path, validation / "cuda_tests.xml"]
        if (validation / "cuda_tests.log").exists():
            files.append(validation / "cuda_tests.log")
        _write_archive(
            root,
            output,
            files,
            "transformer_training_output_manifest.json",
            {
                "kind": "transformer_training_output",
                "dataset_id": dataset_id,
                "device": "cuda",
                "complete": False,
                "completed_seeds": [],
                "expected_seeds": config["experiment_protocol"]["training_seeds"],
                "completed_tuning_trials": count,
                "expected_tuning_trials": len(tuning_grid(config, dataset_id)),
                "selection_run_id": None,
                "scope": "partial_tuning_progress",
            },
        )
        return
    session = json.loads((directory / "session.json").read_text())
    expected = config["experiment_protocol"]["training_seeds"]
    if session.get("dataset_id") != dataset_id or session.get("expected_seeds") != expected:
        raise ValueError("Training session protocol mismatch")
    completed = sorted(int(s) for s in session["finals"])
    complete = set(completed) == set(expected)
    if not set(completed) <= set(expected) or (not complete and not allow_partial):
        raise ValueError(
            "All final seeds are required; use --allow-partial to save unfinished progress"
        )
    selection, files = _selection(root, directory, dataset_id, bundle, config)
    if session["selection_run_id"] != selection["run_id"]:
        raise ValueError("Training session selection mismatch")
    for seed in completed:
        files += _final(
            root, session["finals"][str(seed)], seed, dataset_id, selection, bundle, config
        )
    files += [
        directory / "session.json",
        directory / "selection.json",
        input_path,
        validation / "cuda_tests.xml",
    ]
    if (validation / "cuda_tests.log").exists():
        files.append(validation / "cuda_tests.log")
    _write_archive(
        root,
        output,
        files,
        "transformer_training_output_manifest.json",
        {
            "kind": "transformer_training_output",
            "dataset_id": dataset_id,
            "device": "cuda",
            "complete": complete,
            "completed_seeds": completed,
            "expected_seeds": expected,
            "selection_run_id": selection["run_id"],
            "completed_tuning_trials": len(selection["trials"]),
            "expected_tuning_trials": len(tuning_grid(config, dataset_id)),
            "scope": "project_fine_tuning" if complete else "partial_training_progress",
        },
    )


def main(argv: list[str] | None = None) -> None:
    """Build local inputs or export a selected Colab training session.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--dataset", choices=list(DATASETS))
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.export and args.dataset is None:
        parser.error("--export requires --dataset")
    output = args.output or ROOT / "results/large" / (
        "transformer_training_outputs.zip" if args.export else "transformer_training_input.zip"
    )
    if args.export:
        export_results(ROOT, output, args.dataset, allow_partial=args.allow_partial)
    else:
        build_bundle(ROOT, output)
    logger.info("Transformer archive: %s", output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
