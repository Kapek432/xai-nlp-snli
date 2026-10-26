"""Light grid search for TF-IDF + logistic regression baselines."""

from __future__ import annotations

# ruff: noqa: E402 -- direct script entry points add the project root before local imports.
import itertools
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.tfidf_lr import TfidfLogRegBaseline, write_json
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

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("tune_baselines")


def _load_parquet_splits(task_dir: Path) -> dict[str, pd.DataFrame]:
    splits = {path.stem: pd.read_parquet(path) for path in sorted(task_dir.glob("*.parquet"))}
    if not splits:
        raise FileNotFoundError(
            f"No parquet splits in {task_dir}. Run scripts/prepare_data.py first."
        )
    columns = ["text"] if "text" in splits["train"] else ["premise", "hypothesis"]
    validate_split_separation(splits, columns=columns)
    return splits


def _grid(tuning: dict[str, Any], defaults: dict[str, Any]) -> list[dict[str, Any]]:
    c_values = tuning.get("C", [defaults.get("C", 1.0)])
    ngram_values = [
        tuple(item) for item in tuning.get("ngram_range", [defaults.get("ngram_range", [1, 2])])
    ]
    max_features_values = tuning.get("max_features", [defaults.get("max_features", 50_000)])
    combos: list[dict[str, Any]] = []
    for c_value, ngram, max_features in itertools.product(
        c_values, ngram_values, max_features_values
    ):
        combos.append(
            {
                "C": float(c_value),
                "ngram_range": list(ngram),
                "max_features": int(max_features),
                "min_df": int(defaults.get("min_df", 2)),
            }
        )
    return combos


def _tune_one(
    *,
    mode: str,
    label_names: dict[int, str],
    train: pd.DataFrame,
    val: pd.DataFrame,
    grid: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    for params in grid:
        model = TfidfLogRegBaseline(
            mode=mode,  # type: ignore[arg-type]
            seed=seed,
            C=params["C"],
            ngram_range=tuple(params["ngram_range"]),
            max_features=params["max_features"],
            min_df=params["min_df"],
        )
        model.fit(train, label_names=label_names)
        metrics = model.evaluate(val)
        row = {**params, "val_accuracy": metrics.accuracy, "val_f1_macro": metrics.f1_macro}
        rows.append(row)
        logger.info(
            "%s params=%s val_acc=%.4f",
            mode,
            {key: params[key] for key in ("C", "ngram_range", "max_features")},
            metrics.accuracy,
        )
        if best is None or metrics.accuracy > float(best["val_accuracy"]):
            best = {
                "params": params,
                "val_accuracy": metrics.accuracy,
                "val_f1_macro": metrics.f1_macro,
            }
    assert best is not None
    return {"best": best, "grid_results": rows}


def _run(config: dict[str, Any], run: ExperimentRun) -> None:
    seed = int(config["seed"])
    set_seed(seed)
    baselines_cfg = config.get("baselines", {})
    tuning = baselines_cfg.get("tuning", {})
    if not tuning.get("enabled", True):
        logger.info("Tuning disabled in config; nothing to do")
        return

    processed = Path(config["paths"]["data_processed"])
    results_dir = run.directory / "results"
    defaults = baselines_cfg.get("defaults", {})

    sst2 = _load_parquet_splits(processed / "sst2")
    snli = _load_parquet_splits(processed / "snli")

    report: dict[str, Any] = {"seed": seed, "selection_metric": "val_accuracy", "models": {}}

    for model_key, mode, labels, train, val in (
        ("sst2_tfidf_lr", "sst2", SST2_LABELS, sst2["train"], sst2["val"]),
        ("snli_tfidf_lr", "snli_pair", SNLI_LABELS, snli["train"], snli["val"]),
        (
            "snli_hypothesis_only_tfidf_lr",
            "snli_hypothesis",
            SNLI_LABELS,
            snli["train"],
            snli["val"],
        ),
    ):
        model_defaults = defaults.get(
            mode if mode != "sst2" else "sst2", defaults.get(model_key, {})
        )
        if mode == "sst2":
            model_defaults = defaults.get("sst2", {})
        elif mode == "snli_pair":
            model_defaults = defaults.get("snli_pair", {})
        else:
            model_defaults = defaults.get("snli_hypothesis", {})
        grid = _grid(tuning, model_defaults)
        logger.info("Tuning %s with %d combinations", model_key, len(grid))
        report["models"][model_key] = _tune_one(
            mode=mode,
            label_names=labels,
            train=train,
            val=val,
            grid=grid,
            seed=seed,
        )

    report["run_id"] = run.run_id
    report["data_fingerprints"] = fingerprint_files(training_data_paths(processed), ROOT)
    out = results_dir / "baseline_tuning.json"
    write_json(out, report)
    logger.info("Wrote tuning report to %s", out)

    publication = {
        path: Path(config["paths"]["results"]) / path.relative_to(results_dir)
        for path in results_dir.rglob("*")
        if path.is_file()
    }
    run.publish(publication)


def main() -> None:
    """Tune English TF-IDF baselines on validation data."""
    config = load_config()
    if not config.get("baselines", {}).get("tuning", {}).get("enabled", True):
        logger.info("Tuning disabled in config; nothing to do")
        return
    processed = Path(config["paths"]["data_processed"])
    results = Path(config["paths"]["results"])
    inputs = sorted(processed.glob("*/*.parquet")) + sorted(processed.glob("*/summary.json"))
    with ExperimentRun(ROOT, results, "baseline_tuning", config, inputs) as run:
        _run(config, run)


if __name__ == "__main__":
    main()
