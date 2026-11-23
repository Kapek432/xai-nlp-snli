"""Polish BiLSTM runs: validated splits, macro-F1 selection and separate publication."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

from baselines.tfidf_lr import write_json, write_metrics_csv
from common.config import PROJECT_ROOT
from common.runs import ExperimentRun
from common.tasks import get_dataset
from data_io.prepared import load_prepared_splits
from neural.tokenizer import tokenize
from neural.training import train_bilstm


def input_length_report(frame: pd.DataFrame, *, task_type: str, max_len: int) -> dict[str, Any]:
    """Summarize token lengths and truncation for one dataset split.

    Args:
        frame: Texts or premise/hypothesis pairs to measure.
        task_type: sentiment for single texts, otherwise NLI pairs.
        max_len: Model input limit, including SEP for NLI.

    Returns:
        Example count, truncation counts/fraction and length quantiles.
    """
    if task_type == "sentiment":
        lengths = frame.text.map(lambda text: len(tokenize(text)))  # type: ignore
    else:
        lengths = frame.apply(
            lambda row: len(tokenize(row.premise)) + len(tokenize(row.hypothesis)) + 1,
            axis=1,
        )
    return {
        "n": len(frame),
        "max_len": max_len,
        "truncated_n": int((lengths > max_len).sum()),
        "truncated_fraction": float((lengths > max_len).mean()),
        "p50": float(lengths.quantile(0.5)),
        "p95": float(lengths.quantile(0.95)),
        "p99": float(lengths.quantile(0.99)),
    }


def train_polish_bilstm(
    config: dict[str, Any],
    dataset_id: str,
    *,
    device: torch.device | None = None,
) -> str:
    """Train and publish a Polish BiLSTM with coverage and class-level reports.

    Args:
        config: Project settings and artifact paths.
        dataset_id: Polish dataset identifier.
        device: Optional explicit device for training and reporting.

    Returns:
        Identifier of the completed experiment run.

    Raises:
        ValueError: If the dataset is not Polish or its data/settings fail validation.
    """
    spec = get_dataset(dataset_id)
    if spec.language != "pl":
        raise ValueError("This entrypoint only trains Polish datasets")
    splits, inputs = load_prepared_splits(
        Path(config["paths"]["data_processed"]) / dataset_id, dataset_id
    )
    hparams = dict(config["bilstm"]["defaults"])
    hparams.update(config["bilstm"].get(dataset_id, {}))
    hparams.setdefault("selection_metric", "f1_macro")
    seed = int(config["seed"])
    results = Path(config["paths"]["results"])
    with ExperimentRun(PROJECT_ROOT, results, f"{dataset_id}_bilstm_train", config, inputs) as run:
        model, metrics = train_bilstm(
            splits,
            mode="text" if spec.task_type == "sentiment" else "pair",
            dataset_id=dataset_id,
            label_names=spec.label_names,
            hparams=hparams,
            seed=seed,
            device=device,
        )
        model.run_id = run.run_id
        run.manifest["execution"] = {
            "dataset_id": dataset_id,
            "device": str(model.device),
            "hyperparameters": hparams,
        }
        checkpoint = run.directory / "models" / f"{dataset_id}.pt"
        model.save(checkpoint)
        rows = [
            {
                "model": f"bilstm_{dataset_id}",
                "dataset_id": dataset_id,
                "task": dataset_id,
                "language": "pl",
                "task_type": spec.task_type,
                "family": "bilstm",
                "hypothesis_only": False,
                "split": split,
                **score.as_dict(),
                "run_id": run.run_id,
                "seed": seed,
            }
            for split, score in metrics.items()
        ]
        report: dict[str, Any] = {
            "dataset_id": dataset_id,
            "run_id": run.run_id,
            "seed": seed,
            "hyperparameters": hparams,
            "selection_metric": model.selection_metric,
            "device": str(model.device),
            "history": model.training_history,
            "input_coverage": {},
            "splits": {},
        }
        for split, frame in splits.items():
            report["input_coverage"][split] = input_length_report(
                frame,
                task_type=spec.task_type,
                max_len=model.max_len,
            )
            texts = (
                frame.text.tolist()
                if spec.task_type == "sentiment"
                else list(zip(frame.premise, frame.hypothesis, strict=True))
            )
            # Batching prevents the reporting pass from loading a whole split onto the GPU.
            predictions = []
            batch_size = int(hparams["batch_size"])
            for start in range(0, len(texts), batch_size):
                predictions.extend(model.predict(texts[start : start + batch_size]).tolist())
            report["splits"][split] = {
                "labels": list(spec.labels),
                "confusion_matrix": confusion_matrix(
                    frame.label, predictions, labels=list(spec.label_names)
                ).tolist(),
                "classification_report": classification_report(
                    frame.label,
                    predictions,
                    labels=list(spec.label_names),
                    target_names=list(spec.labels),
                    output_dict=True,
                    zero_division=0,
                ),
            }
        metric_path = run.directory / f"{dataset_id}_bilstm_metrics.csv"
        report_path = run.directory / f"{dataset_id}_bilstm_report.json"
        write_metrics_csv(metric_path, rows)
        write_json(report_path, report)
        run.publish(
            {
                checkpoint: Path(config["paths"]["models"]) / "bilstm" / checkpoint.name,
                metric_path: results / metric_path.name,
                report_path: results / report_path.name,
            }
        )
    return run.run_id
