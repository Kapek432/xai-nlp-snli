"""Reproduce Polish dataset/model figures from validated data and existing checkpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.main import read_metrics
from baselines.tfidf_lr import TfidfLogRegBaseline
from common.config import load_config
from common.runs import ExperimentRun
from common.tasks import get_dataset
from data_io.prepared import load_prepared_splits
from scripts.analyze_baseline_features import (
    _analyze_model,
    _plot_segment_share,
    _plot_signed_bars,
)

COLORS = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
MODEL_LABELS = {
    "sst2_tfidf_lr": "TF-IDF + LR",
    "snli_tfidf_lr": "TF-IDF para",
    "snli_hypothesis_only_tfidf_lr": "TF-IDF tylko H",
    "sst2_bilstm": "BiLSTM",
    "snli_bilstm": "BiLSTM",
    "tfidf_polemo2": "TF-IDF + LR",
    "tfidf_cdsc_e_pair": "TF-IDF para",
    "tfidf_cdsc_e_hypothesis": "TF-IDF tylko H",
    "bilstm_polemo2": "BiLSTM",
    "bilstm_cdsc_e": "BiLSTM",
}


def save(fig, path):
    """Save a tightly laid-out figure and close it.

    Args:
        fig: Matplotlib figure to publish.
        path: Destination image file.
    """
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def metric_chart(rows, path, title):
    """Plot test accuracy and macro-F1 for a list of model results.

    Args:
        rows: Metric records containing model, accuracy and f1_macro.
        path: Destination image file.
        title: Dataset or comparison title.
    """
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    x = np.arange(len(rows))
    for j, (key, label) in enumerate((("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"))):
        values = [getattr(r, key) * 100 for r in rows]
        bars = ax.bar(x + (j - 0.5) * 0.35, values, 0.35, label=label, color=COLORS[j])
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_xticks(x, [MODEL_LABELS.get(r.model, "Większościowy") for r in rows])
    ax.set_ylim(0, 108)
    ax.set_ylabel("%")
    ax.set_title(title + " · test")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    save(fig, path)


def feature_grid(report, path, title):
    """Plot supporting and opposing LR coefficients for each class.

    Args:
        report: Class-level analysis produced by _analyze_model.
        path: Destination image file.
        title: Figure title.
    """
    labels = list(report["classes"])
    cols = 2 if len(labels) == 4 else min(3, len(labels))
    fig, axes = plt.subplots(
        2 if len(labels) == 4 else 1,
        cols,
        figsize=(12, 8 if len(labels) == 4 else 5.8),
        squeeze=False,
    )
    for ax, (label, block) in zip(axes.flat, report["classes"].items()):
        items = block["against_class"][:5][::-1] + block["supports_class"][:5][::-1]
        vals = [float(p["weight"]) for p in items]
        ax.barh(range(len(items)), vals, color=["#E45756" if v < 0 else "#54A24B" for v in vals])
        ax.set_yticks(range(len(items)), [p["feature"] for p in items], fontsize=9)
        ax.axvline(0, c="black", lw=0.7)
        ax.set_title(label)
        ax.set_xlabel("Współczynnik LR")
    fig.suptitle(title)
    save(fig, path)


def main():
    """Publish Polish model and dataset figures from prepared data and reports."""
    config = load_config()
    results = Path(config["paths"]["results"])
    models = Path(config["paths"]["models"]) / "baselines"
    prepared = Path(config["paths"]["data_processed"])
    metrics = read_metrics(results)
    inputs = []
    splits = {}
    paths = {
        "polemo2": models / "polemo2_tfidf_lr.joblib",
        "cdsc_e_pair": models / "cdsc_e_tfidf_lr.joblib",
        "cdsc_e_hypothesis": models / "cdsc_e_hypothesis_only_tfidf_lr.joblib",
    }
    inputs.extend(paths.values())
    for d in ("polemo2", "cdsc_e"):
        splits[d], files = load_prepared_splits(prepared / d, d)
        inputs.extend(files)
        for family in ("baseline", "bilstm"):
            for suffix in ("metrics.csv", "report.json", "train_run.json"):
                inputs.append(results / f"{d}_{family}_{suffix}")
    with ExperimentRun(ROOT, results, "polish_analysis", config, inputs) as run:
        out = run.directory / "figures"
        out.mkdir()
        report = {"kind": "descriptive_analysis", "seed": 42, "datasets": {}, "models": {}}
        for name, path in paths.items():
            model = TfidfLogRegBaseline.load(path)
            analysis = _analyze_model(model)
            analysis["training_run_id"] = model.run_id
            report["models"][name] = analysis
            prefix = {
                "polemo2": "polemo2",
                "cdsc_e_pair": "cdsc_e_pair",
                "cdsc_e_hypothesis": "cdsc_e_hyponly",
            }[name]
            for label, block in analysis["classes"].items():
                _plot_signed_bars(
                    title=f"{prefix} TF-IDF · {label}",
                    supports=block["supports_class"],
                    against=block["against_class"],
                    out_path=out / f"{prefix}_class_features_{label}.png",
                    top_n=8,
                )
            if name != "cdsc_e_pair":
                feature_grid(
                    analysis,
                    out / f"{prefix}_class_features.png",
                    f"{get_dataset(model.dataset_id).title} · cechy LR · {model.input_mode}",
                )
        _plot_segment_share(
            report["models"]["cdsc_e_pair"],
            out / "cdsc_e_pair_segment_weight_share.png",
            dataset_title="CDSC-E",
        )
        for label, block in report["models"]["cdsc_e_pair"]["classes"].items():
            _plot_signed_bars(
                title=f"CDSC-E para · cechy hipotezy · {label}",
                supports=block["hypothesis_supports"],
                against=block["hypothesis_against"],
                out_path=out / f"cdsc_e_pair_hypothesis_features_{label}.png",
                top_n=8,
            )
        for d in ("polemo2", "cdsc_e"):
            spec = get_dataset(d)
            counts = pd.DataFrame(
                {
                    s: frame.label.value_counts().reindex(spec.label_names, fill_value=0)
                    for s, frame in splits[d].items()
                    if s in ("train", "val", "test")
                }
            )
            report["datasets"][d] = {
                "class_counts": counts.to_dict(),
                "training_runs": {
                    f: json.loads((results / f"{d}_{f}_train_run.json").read_text())["run_id"]
                    for f in ("baseline", "bilstm")
                },
            }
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
            rows = [r for r in metrics if r.dataset_id == d and r.split == "test"]
            metric_chart(rows, out / f"{d}_model_comparison.png", spec.title)
            metric_chart(
                [r for r in rows if r.family != "bilstm"],
                out / f"{d}_baseline_metrics.png",
                spec.title + " · baseline",
            )
            if d == "cdsc_e":
                metric_chart(
                    [r for r in rows if r.family != "bilstm"],
                    out / "cdsc_e_pair_vs_hypothesis.png",
                    "CDSC-E · para vs hipoteza",
                )
            history = json.loads((results / f"{d}_bilstm_report.json").read_text())["history"]
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
            axes[0].plot(
                [h["epoch"] for h in history], [h["train_loss"] for h in history], marker="o"
            )
            axes[0].set_title("Train loss")
            axes[1].plot(
                [h["epoch"] for h in history], [h["val_f1_macro"] for h in history], marker="o"
            )
            axes[1].set_title("Walidacja · macro-F1")
            for ax in axes:
                ax.set_xlabel("Epoka")
            fig.suptitle(f"{spec.title} · BiLSTM")
            save(fig, out / f"{d}_bilstm_history.png")
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            baseline = json.loads((results / f"{d}_baseline_report.json").read_text())
            # Report schema stores baseline model blocks under "models".
            baseline_key = "tfidf_polemo2" if d == "polemo2" else "tfidf_cdsc_e_pair"
            base_block = {"splits": baseline["models"][baseline_key]}
            recurrent = json.loads((results / f"{d}_bilstm_report.json").read_text())
            for ax, block, title in zip(axes, [base_block, recurrent], ["TF-IDF + LR", "BiLSTM"]):
                matrix = np.asarray(block["splits"]["test"]["confusion_matrix"])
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
            fig.suptitle(
                f"{spec.title} · test\n"
                "Liczby: liczba przykładów; kolor: procent przykładów w wierszu",
                fontsize=12,
            )
            save(fig, out / f"{d}_confusion_matrices.png")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, d in zip(axes, ("polemo2", "cdsc_e")):
            frame = pd.DataFrame(
                [
                    r.model_dump()
                    for r in metrics
                    if r.dataset_id == d
                    and r.family == "bilstm"
                    and r.split in ("train", "val", "test")
                ]
            ).set_index("split")
            frame = frame.reindex(["train", "val", "test"])
            (frame[["accuracy", "f1_macro"]] * 100).plot.bar(ax=ax, color=COLORS[:2])  # type: ignore
            ax.set_title(get_dataset(d).title)
            ax.set_ylim(0, 105)
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=0)
            ax.legend(["Accuracy", "Macro-F1"])
        fig.suptitle("BiLSTM PL · train/val/test")
        save(fig, out / "pl_bilstm_splits.png")
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(2)
        for j, (key, label) in enumerate((("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"))):
            values = []
            for d in ("polemo2", "cdsc_e"):
                rows = [r for r in metrics if r.dataset_id == d and r.split == "test"]
                b = next(r for r in rows if r.family == "bilstm")
                t = next(r for r in rows if r.family == "tfidf" and not r.hypothesis_only)
                values.append((getattr(b, key) - getattr(t, key)) * 100)
            bars = ax.bar(x + (j - 0.5) * 0.35, values, 0.35, label=label, color=COLORS[j])
            ax.bar_label(bars, fmt="%+.2f", padding=3)
        ax.set_xticks(x, ["PolEmo2.0-IN", "CDSC-E"])
        ax.axhline(0, c="black", lw=0.8)
        ax.set_ylabel("Różnica (p.p.)")
        ax.set_ylim(-7, 12)
        ax.set_title("BiLSTM − TF-IDF · test")
        ax.legend(loc="upper right")
        save(fig, out / "pl_bilstm_vs_tfidf_delta.png")
        payload = run.directory / "polish_analysis.json"
        payload.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        run.publish(
            {
                **{p: results / "figures" / p.name for p in out.glob("*.png")},
                payload: results / "polish_analysis.json",
            }
        )
    print(f"Published Polish analysis: {run.run_id}")


if __name__ == "__main__":
    main()
