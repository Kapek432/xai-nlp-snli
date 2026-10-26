"""Train TF-IDF + LR baselines and export metrics / weight explanations."""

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

from baselines.examples import resolve_snli_examples, resolve_sst2_examples
from baselines.tfidf_lr import (
    train_hypothesis_only,
    train_snli,
    train_sst2,
    write_json,
    write_metrics_csv,
)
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

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train_baselines")


def _load_parquet_splits(task_dir: Path) -> dict[str, pd.DataFrame]:
    splits: dict[str, pd.DataFrame] = {}
    for path in sorted(task_dir.glob("*.parquet")):
        splits[path.stem] = pd.read_parquet(path)
    if not splits:
        raise FileNotFoundError(
            f"No parquet splits in {task_dir}. Run scripts/prepare_data.py first."
        )
    columns = ["text"] if "text" in splits["train"] else ["premise", "hypothesis"]
    validate_split_separation(splits, columns=columns)
    return splits


def _load_tuned_params(results_dir: Path, processed: Path) -> dict[str, dict[str, Any]]:
    path = results_dir / "baseline_tuning.json"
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


def _default_params(config: dict[str, Any], key: str) -> dict[str, Any]:
    return dict(config.get("baselines", {}).get("defaults", {}).get(key, {}))


def _explanation_payload(
    *,
    task: str,
    explanation: Any,
    source: str,
    text: str | None = None,
    premise: str | None = None,
    hypothesis: str | None = None,
    gold_label: int | str | None = None,
    label_names: dict[int, str] | None = None,
) -> dict[str, object]:
    gold: str | int | None = gold_label
    if isinstance(gold_label, int) and label_names is not None:
        gold = label_names.get(gold_label, gold_label)
    payload: dict[str, object] = {
        "task": task,
        "source": source,
        "predicted_label": explanation.predicted_label,
        "gold_label": gold,
        "top_features": [
            {
                "feature": item.word,
                "importance": item.importance,
                "segment": item.segment,
            }
            for item in explanation.attributions
        ],
    }
    if text is not None:
        payload["text"] = text
    if premise is not None:
        payload["premise"] = premise
    if hypothesis is not None:
        payload["hypothesis"] = hypothesis
    return payload


def _run(config: dict[str, Any], run: ExperimentRun) -> None:
    seed = int(config["seed"])
    set_seed(seed)

    processed = Path(config["paths"]["data_processed"])
    models_dir = run.directory / "models" / "baselines"
    source_results_dir = Path(config["paths"]["results"])
    results_dir = run.directory / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    sst2_splits = _load_parquet_splits(processed / "sst2")
    snli_splits = _load_parquet_splits(processed / "snli")
    tuned = _load_tuned_params(source_results_dir, processed)

    sst2_params = tuned.get("sst2_tfidf_lr", _default_params(config, "sst2"))
    snli_params = tuned.get("snli_tfidf_lr", _default_params(config, "snli_pair"))
    hyp_params = tuned.get(
        "snli_hypothesis_only_tfidf_lr", _default_params(config, "snli_hypothesis")
    )

    rows: list[dict[str, object]] = []

    sst2_model, sst2_metrics = train_sst2(sst2_splits, seed=seed, params=sst2_params)
    sst2_model.run_id = run.run_id
    sst2_model.save(models_dir / "sst2_tfidf_lr.joblib")
    for split_name, metrics in sst2_metrics.items():
        rows.append(
            {
                "model": "sst2_tfidf_lr",
                "split": split_name,
                **metrics.as_dict(),
                "run_id": run.run_id,
            }
        )

    snli_model, snli_metrics = train_snli(snli_splits, seed=seed, params=snli_params)
    snli_model.run_id = run.run_id
    snli_model.save(models_dir / "snli_tfidf_lr.joblib")
    for split_name, metrics in snli_metrics.items():
        rows.append(
            {
                "model": "snli_tfidf_lr",
                "split": split_name,
                **metrics.as_dict(),
                "run_id": run.run_id,
            }
        )

    hyp_model, hyp_metrics = train_hypothesis_only(snli_splits, seed=seed, params=hyp_params)
    hyp_model.run_id = run.run_id
    hyp_model.save(models_dir / "snli_hypothesis_only_tfidf_lr.joblib")
    for split_name, metrics in hyp_metrics.items():
        rows.append(
            {
                "model": "snli_hypothesis_only_tfidf_lr",
                "split": split_name,
                **metrics.as_dict(),
                "run_id": run.run_id,
            }
        )

    write_metrics_csv(results_dir / "baseline_metrics.csv", rows)
    write_json(
        results_dir / "baseline_hparams.json",
        {
            "sst2_tfidf_lr": sst2_params,
            "snli_tfidf_lr": snli_params,
            "snli_hypothesis_only_tfidf_lr": hyp_params,
            "source": "tuning" if tuned else "config_defaults",
            "run_id": run.run_id,
        },
    )

    top_k = int(config.get("baselines", {}).get("examples", {}).get("top_k_features", 12))
    examples: list[dict[str, object]] = []

    for item in resolve_sst2_examples(config, sst2_splits):
        explanation = sst2_model.explain_linear(item["text"], top_k=top_k)
        examples.append(
            _explanation_payload(
                task="sst2",
                explanation=explanation,
                source=str(item["source"]),
                text=item["text"],
                gold_label=item.get("gold_label"),
                label_names=SST2_LABELS,
            )
        )

    for item in resolve_snli_examples(config, snli_splits):
        pair = (str(item["premise"]), str(item["hypothesis"]))
        for model, task_name in (
            (snli_model, "snli_pair"),
            (hyp_model, "snli_hypothesis_only"),
        ):
            explanation = model.explain_linear(pair, top_k=top_k)
            examples.append(
                _explanation_payload(
                    task=task_name,
                    explanation=explanation,
                    source=str(item["source"]),
                    premise=pair[0],
                    hypothesis=pair[1],
                    gold_label=item.get("gold_label"),
                    label_names=SNLI_LABELS,
                )
            )

    artifact_coefs = {
        SNLI_LABELS[class_index]: [
            {"feature": name, "weight": weight}
            for name, weight in hyp_model.top_coefficients(class_index=class_index, top_k=15)
        ]
        for class_index in sorted(SNLI_LABELS)
    }
    write_json(
        results_dir / "baseline_explanations.json",
        {
            "label_names": {"sst2": SST2_LABELS, "snli": SNLI_LABELS},
            "examples": examples,
            "hypothesis_only_top_coefficients": artifact_coefs,
        },
    )
    logger.info("Baseline training finished; metrics at %s", results_dir / "baseline_metrics.csv")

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
    """Train and publish English TF-IDF baselines and their reports."""
    config = load_config()
    processed = Path(config["paths"]["data_processed"])
    results = Path(config["paths"]["results"])
    inputs = sorted(processed.glob("*/*.parquet")) + sorted(processed.glob("*/summary.json"))
    tuning = results / "baseline_tuning.json"
    if tuning.exists():
        inputs.append(tuning)
    with ExperimentRun(ROOT, results, "baseline_train", config, inputs) as run:
        _run(config, run)


if __name__ == "__main__":
    main()
