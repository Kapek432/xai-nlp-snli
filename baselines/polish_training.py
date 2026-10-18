"""Dataset-scoped Polish baseline runs, with verified preparation provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from baselines.tfidf_lr import TfidfLogRegBaseline, write_json, write_metrics_csv
from common.config import PROJECT_ROOT
from common.runs import ExperimentRun
from common.tasks import get_dataset
from data_io.validation import validate_split_separation


def _prepared_splits(
    directory: Path, dataset_id: str
) -> tuple[dict[str, pd.DataFrame], list[Path]]:
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    inputs = [summary_path]
    splits = {}
    for name, info in summary.get("splits", {}).items():
        if name not in {"train", "val", "test", "test_explain", "test_explain_slow"}:
            raise ValueError(f"Unknown prepared split: {name}")
        path = directory / f"{name}.parquet"
        if hashlib.sha256(path.read_bytes()).hexdigest() != info.get("sha256"):
            raise ValueError(f"SHA-256 mismatch for {path}; regenerate prepared data")
        splits[name] = pd.read_parquet(path)
        inputs.append(path)
    spec = get_dataset(dataset_id)
    if summary.get("dataset_id") != dataset_id or summary.get("language") != "pl":
        raise ValueError("Prepared dataset metadata does not match requested Polish dataset")
    if summary.get("label_names") != {str(k): v for k, v in spec.label_names.items()}:
        raise ValueError("Prepared label schema does not match the dataset")
    if not {"train", "val", "test"} <= splits.keys():
        raise ValueError("Prepared data must contain train, val and test splits")
    for name, frame in splits.items():
        if frame.empty or not set(frame.label) <= set(spec.label_names):
            raise ValueError(f"Empty or invalid labels in split {name}")
    columns = ["text"] if spec.task_type == "sentiment" else ["premise", "hypothesis"]
    validate_split_separation(splits, columns=columns)
    return splits, inputs


def train_polish_baselines(config: dict[str, Any], dataset_id: str) -> str:
    spec = get_dataset(dataset_id)
    if spec.language != "pl":
        raise ValueError("This entrypoint only trains Polish datasets")
    processed = Path(config["paths"]["data_processed"]) / dataset_id
    splits, inputs = _prepared_splits(processed, dataset_id)
    seed = int(config["seed"])
    results = Path(config["paths"]["results"])
    with ExperimentRun(
        PROJECT_ROOT, results, f"{dataset_id}_baseline_train", config, inputs
    ) as run:
        variants = [(f"tfidf_{dataset_id}", "text", f"{dataset_id}_tfidf_lr.joblib")]
        if spec.task_type == "nli":
            variants = [
                (f"tfidf_{dataset_id}_pair", "pair", f"{dataset_id}_tfidf_lr.joblib"),
                (
                    f"tfidf_{dataset_id}_hypothesis",
                    "hypothesis",
                    f"{dataset_id}_hypothesis_only_tfidf_lr.joblib",
                ),
            ]
        rows = []
        report: dict[str, Any] = {"dataset_id": dataset_id, "run_id": run.run_id, "models": {}}
        publication = {}
        labels = list(spec.label_names)
        majority_label = int(splits["train"].label.mode().iloc[0])
        trained: list[tuple[str, TfidfLogRegBaseline | None]] = []
        for model_id, mode, filename in variants:
            params = dict(config["baselines"]["defaults"].get(dataset_id, {}))
            if "ngram_range" in params:
                params["ngram_range"] = tuple(params["ngram_range"])
            model = TfidfLogRegBaseline(mode=mode, dataset_id=dataset_id, seed=seed, **params)
            model.fit(splits["train"], label_names=spec.label_names)
            model.run_id = run.run_id
            checkpoint = run.directory / "models" / filename
            model.save(checkpoint)
            publication[checkpoint] = Path(config["paths"]["models"]) / "baselines" / filename
            trained.append((model_id, model))
        trained.append((f"majority_{dataset_id}", None))
        for model_id, model in trained:
            report["models"][model_id] = {}
            for split, frame in splits.items():
                predicted = (
                    model.predict(model._inputs_from_frame(frame))
                    if model is not None
                    else np.full(len(frame), majority_label)
                )
                gold = frame.label.to_numpy()
                rows.append(
                    {
                        "model": model_id,
                        "dataset_id": dataset_id,
                        "task": dataset_id,
                        "language": spec.language,
                        "task_type": spec.task_type,
                        "family": "tfidf" if model is not None else "majority",
                        "hypothesis_only": model is not None and model.input_mode == "hypothesis",
                        "split": split,
                        "accuracy": float(accuracy_score(gold, predicted)),
                        "f1_macro": float(
                            f1_score(
                                gold, predicted, labels=labels, average="macro", zero_division=0
                            )
                        ),
                        "f1_weighted": float(
                            f1_score(
                                gold, predicted, labels=labels, average="weighted", zero_division=0
                            )
                        ),
                        "n": len(frame),
                        "run_id": run.run_id,
                        "seed": seed,
                    }
                )
                report["models"][model_id][split] = {
                    "labels": list(spec.labels),
                    "confusion_matrix": confusion_matrix(gold, predicted, labels=labels).tolist(),
                    "classification_report": classification_report(
                        gold,
                        predicted,
                        labels=labels,
                        target_names=list(spec.labels),
                        output_dict=True,
                        zero_division=0,
                    ),
                }
        metrics_path = run.directory / f"{dataset_id}_baseline_metrics.csv"
        report_path = run.directory / f"{dataset_id}_baseline_report.json"
        write_metrics_csv(metrics_path, rows)
        write_json(report_path, report)
        publication.update(
            {metrics_path: results / metrics_path.name, report_path: results / report_path.name}
        )
        run.publish(publication)
    return run.run_id
