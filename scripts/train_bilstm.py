"""Train scratch-embedding BiLSTM models for SST-2 and SNLI."""

from __future__ import annotations

# ruff: noqa: E402 -- direct script entry points add the project root before local imports.
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import load_config
from common.runs import (
    ExperimentRun,
    training_data_paths,
    tuning_matches_data,
)
from common.seed import set_seed
from data_io.snli import LABEL_NAMES as SNLI_LABELS
from data_io.sst2 import LABEL_NAMES as SST2_LABELS
from data_io.validation import validate_split_separation
from neural.training import train_bilstm

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train_bilstm")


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


def _write_metrics_csv(path: Path, rows: list[dict[str, object]]) -> None:
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _task_hparams(config: dict[str, Any], task: str) -> dict[str, Any]:
    bilstm = config.get("bilstm", {})
    shared = dict(bilstm.get("defaults", {}))
    shared.update(dict(bilstm.get(task, {})))
    return shared


def _load_tuned_params(results_dir: Path, processed: Path) -> dict[str, dict[str, Any]]:
    path = results_dir / "bilstm_tuning.json"
    if not path.exists():
        logger.info("No tuning file at %s; using config defaults", path)
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    tuned: dict[str, dict[str, Any]] = {}
    for model_name, block in payload.get("models", {}).items():
        task = model_name.split("_", 1)[0]
        if task not in {"sst2", "snli"}:
            continue
        if not tuning_matches_data(payload, training_data_paths(processed, (task,)), ROOT):
            logger.warning("Ignoring stale or unversioned tuning for %s at %s", model_name, path)
            continue
        tuned[model_name] = dict(block["best"]["params"])
    logger.info("Loaded tuned params for: %s", ", ".join(sorted(tuned)))
    return tuned


def _merge_hparams(base: dict[str, Any], tuned: dict[str, Any] | None) -> dict[str, Any]:
    """Apply tuned search parameters while retaining the full-training budget.

    Args:
        base: Full-training settings including epochs and patience.
        tuned: Optional best grid-search parameters.

    Returns:
        Merged hyperparameters without replacing full-training epochs or patience.
    """
    merged = dict(base)
    if not tuned:
        return merged
    for key in ("hidden_size", "lr", "dropout", "embed_dim", "num_layers"):
        if key in tuned:
            merged[key] = tuned[key]
    return merged


def _run(config: dict[str, Any], run: ExperimentRun) -> None:
    seed = int(config["seed"])
    set_seed(seed)

    processed = Path(config["paths"]["data_processed"])
    models_dir = run.directory / "models" / "bilstm"
    source_results_dir = Path(config["paths"]["results"])
    results_dir = run.directory / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    tuned = _load_tuned_params(source_results_dir, processed)
    sst2_hparams = _merge_hparams(_task_hparams(config, "sst2"), tuned.get("sst2_bilstm"))
    snli_hparams = _merge_hparams(_task_hparams(config, "snli"), tuned.get("snli_bilstm"))

    rows: list[dict[str, object]] = []
    hparams_out: dict[str, Any] = {
        "sst2_bilstm": sst2_hparams,
        "snli_bilstm": snli_hparams,
        "embedding": "scratch",
        "nli_encoding": "single_sequence_sep_balanced_v2",
        "run_id": run.run_id,
        "source": "tuning" if tuned else "config_defaults",
    }

    sst2_splits = _load_parquet_splits(processed / "sst2")
    sst2_model, sst2_metrics = train_bilstm(
        sst2_splits,
        mode="sst2",
        label_names=SST2_LABELS,
        hparams=sst2_hparams,
        seed=seed,
    )
    sst2_model.run_id = run.run_id
    sst2_model.save(models_dir / "sst2.pt")
    for split_name, metrics in sst2_metrics.items():
        rows.append(
            {"model": "sst2_bilstm", "split": split_name, **metrics.as_dict(), "run_id": run.run_id}
        )

    snli_splits = _load_parquet_splits(processed / "snli")
    # Prefer full eval splits; train is already the prepared subset.
    snli_eval_splits = {
        key: snli_splits[key] for key in ("train", "val", "test") if key in snli_splits
    }
    snli_model, snli_metrics = train_bilstm(
        snli_eval_splits,
        mode="snli",
        label_names=SNLI_LABELS,
        hparams=snli_hparams,
        seed=seed,
    )
    snli_model.run_id = run.run_id
    snli_model.save(models_dir / "snli.pt")
    for split_name, metrics in snli_metrics.items():
        rows.append(
            {"model": "snli_bilstm", "split": split_name, **metrics.as_dict(), "run_id": run.run_id}
        )

    _write_metrics_csv(results_dir / "bilstm_metrics.csv", rows)
    _write_json(results_dir / "bilstm_hparams.json", hparams_out)
    logger.info("BiLSTM training finished; metrics at %s", results_dir / "bilstm_metrics.csv")

    publication = {
        path: Path(config["paths"]["results"]) / path.relative_to(results_dir)
        for path in results_dir.rglob("*")
        if path.is_file()
    }
    publication.update(
        {
            path: Path(config["paths"]["models"]) / path.relative_to(run.directory / "models")
            for path in (run.directory / "models").rglob("*")
            if path.is_file()
        }
    )
    run.publish(publication)


def main() -> None:
    """Train and publish the requested English BiLSTM checkpoints."""
    config = load_config()
    processed = Path(config["paths"]["data_processed"])
    results = Path(config["paths"]["results"])
    inputs = sorted(processed.glob("*/*.parquet")) + sorted(processed.glob("*/summary.json"))
    tuning = results / "bilstm_tuning.json"
    if tuning.exists():
        inputs.append(tuning)
    with ExperimentRun(ROOT, results, "bilstm_train", config, inputs) as run:
        _run(config, run)


if __name__ == "__main__":
    main()
