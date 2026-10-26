"""Light grid search for scratch-embedding BiLSTM (prefer GPU / Colab)."""

from __future__ import annotations

# ruff: noqa: E402 -- direct script entry points add the project root before local imports.
import argparse
import gc
import itertools
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import load_config
from common.runs import (
    ExperimentRun,
    fingerprint_files,
    training_data_paths,
)
from common.seed import set_seed
from data_io.snli import LABEL_NAMES as SNLI_LABELS
from data_io.sst2 import LABEL_NAMES as SST2_LABELS
from data_io.validation import validate_split_separation
from neural.training import train_bilstm

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("tune_bilstm")

TUNABLE_KEYS = ("hidden_size", "lr", "dropout", "embed_dim", "num_layers")


def _load_parquet_splits(task_dir: Path) -> dict[str, pd.DataFrame]:
    splits: dict[str, pd.DataFrame] = {}
    for path in sorted(task_dir.glob("*.parquet")):
        if path.stem.endswith("_explain"):
            continue
        splits[path.stem] = pd.read_parquet(path)
    if "train" not in splits or "val" not in splits:
        raise FileNotFoundError(
            f"Need train/val parquet in {task_dir}. Run scripts/prepare_data.py first."
        )
    columns = ["text"] if "text" in splits["train"] else ["premise", "hypothesis"]
    validate_split_separation(splits, columns=columns)
    return splits


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _task_base_hparams(config: dict[str, Any], task: str) -> dict[str, Any]:
    bilstm = config.get("bilstm", {})
    shared = dict(bilstm.get("defaults", {}))
    shared.update(dict(bilstm.get(task, {})))
    return shared


def _grid(tuning: dict[str, Any], base: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the Cartesian product of searchable BiLSTM settings.

    Args:
        tuning: Configuration of search values and search training budget.
        base: Default model settings retained outside the search dimensions.

    Returns:
        One hyperparameter dictionary per grid configuration.
    """
    axes: dict[str, list[Any]] = {}
    for key in TUNABLE_KEYS:
        if key in tuning and isinstance(tuning[key], list) and tuning[key]:
            axes[key] = list(tuning[key])
        elif key in base:
            axes[key] = [base[key]]
    keys = list(axes.keys())
    combos: list[dict[str, Any]] = []
    for values in itertools.product(*(axes[key] for key in keys)):
        params = dict(base)
        for key, value in zip(keys, values, strict=True):
            params[key] = value
        # Tuning may override epoch budget independently of final train defaults.
        if "epochs" in tuning:
            params["epochs"] = int(tuning["epochs"])
        if "patience" in tuning:
            params["patience"] = int(tuning["patience"])
        combos.append(params)
    return combos


def _free_device_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _tune_task(
    *,
    model_key: str,
    mode: str,
    label_names: dict[int, str],
    splits: dict[str, pd.DataFrame],
    grid: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    tune_splits = {"train": splits["train"], "val": splits["val"]}

    for index, params in enumerate(grid, start=1):
        logger.info(
            "%s trial %d/%d hidden=%s lr=%s dropout=%s embed=%s layers=%s",
            model_key,
            index,
            len(grid),
            params.get("hidden_size"),
            params.get("lr"),
            params.get("dropout"),
            params.get("embed_dim"),
            params.get("num_layers"),
        )
        _free_device_memory()
        set_seed(seed)
        _, metrics = train_bilstm(
            tune_splits,
            mode=mode,  # type: ignore[arg-type]
            label_names=label_names,
            hparams=params,
            seed=seed,
            eval_splits=["val"],
        )
        val = metrics["val"]
        searchable = {key: params[key] for key in TUNABLE_KEYS if key in params}
        row = {
            **searchable,
            "epochs": params.get("epochs"),
            "patience": params.get("patience"),
            "val_accuracy": val.accuracy,
            "val_f1_macro": val.f1_macro,
        }
        rows.append(row)
        logger.info("%s trial %d val_acc=%.4f", model_key, index, val.accuracy)
        if best is None or val.accuracy > float(best["val_accuracy"]):
            best = {
                "params": {
                    **searchable,
                    "epochs": params.get("epochs"),
                    "patience": params.get("patience"),
                },
                "val_accuracy": val.accuracy,
                "val_f1_macro": val.f1_macro,
            }
        _free_device_memory()

    assert best is not None
    return {"best": best, "grid_results": rows}


def _run(config: dict[str, Any], run: ExperimentRun, wanted: set[str]) -> None:
    seed = int(config["seed"])
    set_seed(seed)

    bilstm_cfg = config.get("bilstm", {})
    tuning = bilstm_cfg.get("tuning", {})
    if not tuning.get("enabled", True):
        logger.info("BiLSTM tuning disabled in config; nothing to do")
        return

    processed = Path(config["paths"]["data_processed"])
    results_dir = run.directory / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else (
            "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
        )
    )
    logger.info("Tuning device: %s", device)

    report: dict[str, Any] = {
        "seed": seed,
        "selection_metric": "val_accuracy",
        "device": device,
        "models": {},
    }

    task_specs: list[tuple[str, str, dict[int, str], Path]] = []
    if "sst2" in wanted:
        task_specs.append(("sst2_bilstm", "sst2", SST2_LABELS, processed / "sst2"))
    if "snli" in wanted:
        task_specs.append(("snli_bilstm", "snli", SNLI_LABELS, processed / "snli"))
    if not task_specs:
        raise ValueError("No valid tuning tasks")

    for model_key, mode, labels, task_dir in task_specs:
        base = _task_base_hparams(config, mode)
        grid = _grid(tuning, base)
        logger.info("Tuning %s with %d combinations", model_key, len(grid))
        splits = _load_parquet_splits(task_dir)
        report["models"][model_key] = _tune_task(
            model_key=model_key,
            mode=mode,
            label_names=labels,
            splits=splits,
            grid=grid,
            seed=seed,
        )
        best_block = report["models"][model_key]["best"]
        logger.info(
            "%s best val_acc=%.4f params=%s",
            model_key,
            best_block["val_accuracy"],
            best_block["params"],
        )

    report["run_id"] = run.run_id
    report["data_fingerprints"] = fingerprint_files(
        training_data_paths(processed, tuple(sorted(wanted))), ROOT
    )
    out = results_dir / "bilstm_tuning.json"
    _write_json(out, report)
    logger.info("Wrote tuning report to %s", out)

    publication = {
        path: Path(config["paths"]["results"]) / path.relative_to(results_dir)
        for path in results_dir.rglob("*")
        if path.is_file()
    }
    run.publish(publication)


def main() -> None:
    """Tune requested English BiLSTM models on validation data."""
    parser = argparse.ArgumentParser(description="Light BiLSTM hyperparameter grid search")
    parser.add_argument(
        "--tasks",
        default="sst2,snli",
        help="Comma-separated tasks: sst2, snli (default: both)",
    )
    args = parser.parse_args()
    wanted = {item.strip() for item in args.tasks.split(",") if item.strip()}

    if not wanted or wanted - {"sst2", "snli"}:
        parser.error("--tasks must contain sst2 and/or snli")
    config = load_config()
    if not config.get("bilstm", {}).get("tuning", {}).get("enabled", True):
        logger.info("Tuning disabled in config; nothing to do")
        return
    processed = Path(config["paths"]["data_processed"])
    results = Path(config["paths"]["results"])
    inputs = sorted(processed.glob("*/*.parquet")) + sorted(processed.glob("*/summary.json"))
    with ExperimentRun(ROOT, results, "bilstm_tuning", config, inputs) as run:
        _run(config, run, wanted)


if __name__ == "__main__":
    main()
