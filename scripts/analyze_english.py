"""Reproduce EN analyses from existing checkpoints, verifying test predictions first."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.main import read_metrics
from api.schemas import MetricRow
from baselines.tfidf_lr import TfidfLogRegBaseline
from common.config import load_config
from common.runs import ExperimentRun
from common.tasks import get_dataset
from neural.bilstm import BiLSTMPredictProba
from scripts.analyze_baseline_features import _analyze_model
from scripts.analyze_polish import COLORS, feature_grid, metric_chart, save


def main():
    """Reproduce English test metrics and publish model-comparison figures."""
    torch.set_num_threads(2)
    config = load_config()
    results = Path(config["paths"]["results"])
    processed = Path(config["paths"]["data_processed"])
    models = Path(config["paths"]["models"])
    recorded = [r for r in read_metrics(results) if r.family != "majority"]
    inputs = [
        results / name
        for name in (
            "baseline_metrics.csv",
            "bilstm_metrics.csv",
            "baseline_train_run.json",
            "bilstm_train_run.json",
        )
    ]
    paths = {
        "sst2_tfidf_lr": models / "baselines/sst2_tfidf_lr.joblib",
        "snli_tfidf_lr": models / "baselines/snli_tfidf_lr.joblib",
        "snli_hypothesis_only_tfidf_lr": models / "baselines/snli_hypothesis_only_tfidf_lr.joblib",
        "sst2_bilstm": models / "bilstm/sst2.pt",
        "snli_bilstm": models / "bilstm/snli.pt",
    }
    inputs += list(paths.values())
    inputs += [
        processed / d / f"{split}.parquet"
        for d in ("sst2", "snli")
        for split in ("train", "val", "test")
    ]
    with ExperimentRun(ROOT, results, "english_analysis", config, inputs) as run:
        out = run.directory / "figures"
        out.mkdir()
        report = {"datasets": {}, "models": {}, "history_available": {}, "input_coverage": {}}
        majority_rows = []
        all_rows = []
        for d in ("sst2", "snli"):
            spec = get_dataset(d)
            splits = {
                split: pd.read_parquet(processed / d / f"{split}.parquet")
                for split in ("train", "val", "test")
            }
            train_counts = splits["train"].label.value_counts().sort_index()
            majority = int(train_counts.idxmax())
            report["datasets"][d] = {
                "majority_label": spec.label_names[majority],
                "class_counts": {
                    s: f.label.value_counts().sort_index().to_dict() for s, f in splits.items()
                },
            }
            counts = pd.DataFrame(
                {
                    split: f.label.value_counts().reindex(spec.label_names, fill_value=0)  # type: ignore
                    for split, f in splits.items()
                }
            )
            percentages = counts.div(counts.sum(axis=0), axis=1) * 100
            fig, ax = plt.subplots(figsize=(8, 4.5))
            percentages.T.rename(columns=spec.label_names).plot.bar(ax=ax, color=COLORS)  # type: ignore
            ax.set_ylim(0, 105)
            ax.set_ylabel("Udział klasy (%)")
            ax.set_title(f"{spec.title} · rozkład klas")
            ax.tick_params(axis="x", rotation=0)
            ax.legend(loc="upper right")
            for container in ax.containers:
                ax.bar_label(container, fmt="%.1f", padding=2, fontsize=8)  # type: ignore
            save(fig, out / f"{d}_class_distribution.png")
            rows = [r for r in recorded if r.dataset_id == d and r.split == "test"]
            predictions = {}
            frame = splits["test"]
            y = frame.label.to_numpy()
            batch = (
                frame.text.tolist()
                if spec.task_type == "sentiment"
                else list(zip(frame.premise, frame.hypothesis))
            )
            for row in rows:
                if row.family == "bilstm":
                    model = BiLSTMPredictProba.load(paths[row.model])
                    p = np.concatenate(
                        [model.predict_proba(batch[i : i + 48]) for i in range(0, len(batch), 48)]
                    )
                    report["history_available"][d] = bool(model.training_history)
                    report["input_coverage"][d] = {
                        "n": len(batch),
                        "truncated_n": sum(c["truncated"] for c in model.input_coverage(batch)),
                    }
                else:
                    model = TfidfLogRegBaseline.load(paths[row.model])
                    p = model.predict_proba(batch)
                    analysis = _analyze_model(model)
                    report["models"][row.model] = {
                        "training_run_id": model.run_id,
                        "features": analysis,
                    }
                    if not row.hypothesis_only and d == "sst2":
                        feature_grid(analysis, out / "sst2_class_features.png", "SST-2 · cechy LR")
                    if row.hypothesis_only:
                        feature_grid(
                            analysis,
                            out / "snli_hyponly_class_features.png",
                            "SNLI · cechy modelu hipotezy",
                        )
                pred = p.argmax(axis=1)
                predictions[row.family if not row.hypothesis_only else "hypothesis"] = pred
                actual = {
                    "accuracy": accuracy_score(y, pred),
                    "f1_macro": f1_score(y, pred, average="macro", labels=list(spec.label_names)),
                }
                for k, v in actual.items():
                    if abs(v - getattr(row, k)) > 1e-12:
                        raise ValueError(f"Test reproduction mismatch: {row.model} {k}")
                report["models"].setdefault(row.model, {})["training_run_id"] = model.run_id
                report["models"][row.model]["test_metrics_reproduced"] = actual
            for split, f in splits.items():
                pred = np.full(len(f), majority)
                majority_rows.append(
                    MetricRow(
                        model=f"{d}_majority",
                        dataset_id=d,
                        task=d,
                        language="en",
                        task_type=spec.task_type,
                        family="majority",
                        hypothesis_only=False,
                        split=split,
                        accuracy=accuracy_score(f.label, pred),  # type: ignore
                        f1_macro=f1_score(
                            f.label, pred, average="macro", labels=list(spec.label_names)
                        ),  # type: ignore
                        f1_weighted=f1_score(
                            f.label, pred, average="weighted", labels=list(spec.label_names)
                        ),  # type: ignore
                        n=len(f),
                        run_id=run.run_id,
                        seed=config["seed"],
                    )
                )
            rows += [r for r in majority_rows if r.dataset_id == d and r.split == "test"]
            rows.sort(
                key=lambda r: (
                    {"tfidf": 0, "majority": 1, "bilstm": 2}[r.family],
                    r.hypothesis_only,
                )
            )
            all_rows += rows
            metric_chart(rows, out / f"{d}_model_comparison.png", spec.title)
            metric_chart(
                [r for r in rows if r.family != "bilstm"],
                out / f"{d}_baseline_metrics.png",
                spec.title + " · baseline",
            )
            if d == "snli":
                metric_chart(
                    [r for r in rows if r.family != "bilstm"],
                    out / "snli_pair_vs_hypothesis_metrics.png",
                    "SNLI · para vs hipoteza",
                )
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            for ax, family, title in zip(axes, ("tfidf", "bilstm"), ("TF-IDF + LR", "BiLSTM")):
                matrix = confusion_matrix(y, predictions[family], labels=list(spec.label_names))
                rates = matrix / matrix.sum(axis=1, keepdims=True)
                ax.imshow(rates, vmin=0, vmax=1, cmap="Blues")
                ax.set_xticks(range(len(spec.labels)), spec.labels, rotation=35, ha="right")
                ax.set_yticks(range(len(spec.labels)), spec.labels)
                for i in range(len(matrix)):
                    for j in range(len(matrix)):
                        ax.text(
                            j,
                            i,
                            str(matrix[i, j]),
                            ha="center",
                            va="center",
                            color="white" if rates[i, j] > 0.5 else "black",
                        )
                ax.set_title(title)
                ax.set_xlabel("Predykcja")
                ax.set_ylabel("Etykieta rzeczywista")
                model_id = f"{d}_tfidf_lr" if family == "tfidf" else f"{d}_bilstm"
                report["models"].setdefault(model_id, {})["test_confusion_matrix"] = matrix.tolist()
            fig.suptitle(
                f"{spec.title} · test\n"
                "Liczby: liczba przykładów; kolor: procent przykładów w wierszu",
                fontsize=12,
            )
            save(fig, out / f"{d}_confusion_matrices.png")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, d in zip(axes, ("sst2", "snli")):
            f = pd.DataFrame(
                [
                    r.model_dump()
                    for r in recorded
                    if r.dataset_id == d
                    and r.family == "bilstm"
                    and r.split in ("train", "val", "test")
                ]
            ).set_index("split")
            f = f.reindex(["train", "val", "test"])
            (f[["accuracy", "f1_macro"]] * 100).plot.bar(ax=ax, color=COLORS[:2])  # type: ignore
            ax.set_title(get_dataset(d).title)
            ax.set_ylim(0, 105)
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=0)
            ax.legend(["Accuracy", "Macro-F1"])
        fig.suptitle("BiLSTM EN · train/val/test")
        save(fig, out / "en_bilstm_splits.png")
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(2)
        for j, (key, label) in enumerate((("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"))):
            values = []
            for d in ("sst2", "snli"):
                rows = [r for r in all_rows if r.dataset_id == d]
                b = next(r for r in rows if r.family == "bilstm")
                t = next(r for r in rows if r.family == "tfidf" and not r.hypothesis_only)
                values.append((getattr(b, key) - getattr(t, key)) * 100)
            bars = ax.bar(x + (j - 0.5) * 0.35, values, 0.35, label=label, color=COLORS[j])
            ax.bar_label(bars, fmt="%+.2f", padding=3)
        ax.set_xticks(x, ["SST-2", "SNLI"])
        ax.axhline(0, c="black", lw=0.8)
        ax.set_ylabel("Różnica (p.p.)")
        ax.set_ylim(-7, 12)
        ax.set_title("BiLSTM − TF-IDF · test")
        ax.legend(loc="upper right")
        save(fig, out / "en_bilstm_vs_tfidf_delta.png")
        payload = run.directory / "english_analysis.json"
        payload.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        csv = run.directory / "en_majority_metrics.csv"
        pd.DataFrame([r.model_dump() for r in majority_rows]).to_csv(csv, index=False)
        run.publish(
            {
                **{p: results / "figures" / p.name for p in out.glob("*.png")},
                payload: results / payload.name,
                csv: results / csv.name,
            }
        )
    print(f"Published EN analysis {run.run_id}")


if __name__ == "__main__":
    main()
