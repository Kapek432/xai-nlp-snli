"""Render model gallery figures from saved results.

Run from the repository root with python -m scripts.export_web_model_figures.
"""

from __future__ import annotations

import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from common.tasks import get_dataset
from scripts.export_web_model_metrics import EMBEDDINGS, RESULTS, SEEDS, verified_transformer_runs

FIGURES = RESULTS / "figures"
LABELS = {
    "negative": "Negatywna",
    "positive": "Pozytywna",
    "neutral": "Neutralna",
    "ambiguous": "Ambiwalentna",
    "entailment": "Wynikanie",
    "contradiction": "Sprzeczność",
}


def _confusion_figure(dataset, runs):
    spec = get_dataset(dataset)
    labels = [LABELS[label] for label in spec.labels]
    tests = [run["metrics"]["test"] for run in runs]
    matrices = np.array([test["confusion_matrix"] for test in tests])
    supports = matrices.sum(axis=2)
    if (
        matrices.shape != (len(SEEDS), len(labels), len(labels))
        or np.any(matrices < 0)
        or np.any(supports <= 0)
        or not np.all(supports == supports[0])
        or supports[0].sum() != tests[0]["n"]
        or any(test["n"] != tests[0]["n"] for test in tests)
    ):
        raise ValueError(f"Inconsistent test confusion matrices for {dataset}")

    mean = (matrices / supports[:, :, None]).mean(axis=0) * 100
    model = "DistilBERT" if spec.language == "en" else "HerBERT"
    fig, ax = plt.subplots(figsize=(6.9, 4.1), layout="constrained")
    ax.imshow(mean, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(
        range(len(labels)),
        [f"{label} (n={n})" for label, n in zip(labels, supports[0], strict=True)],
    )
    ax.set_xlabel("Klasa przewidziana")
    ax.set_ylabel("Klasa rzeczywista")
    ax.set_title(f"{model} · test · średnia z seedów 42, 43 i 44")
    for (row, col), value in np.ndenumerate(mean):
        ax.text(
            col,
            row,
            f"{value:.1f}%".replace(".", ","),
            ha="center",
            va="center",
            color="white" if value >= 60 else "#142234",
        )
    fig.savefig(FIGURES / f"stage3_{dataset}_transformer_confusion.png", dpi=170)
    plt.close(fig)


def _paired_figure(dataset, pairs, limits):
    labels = [EMBEDDINGS[pair["b"].rsplit("--", 1)[-1]] for pair in pairs]
    deltas = 100 * np.array([pair["b_minus_a"]["f1_macro"]["seeds"] for pair in pairs])
    fig, ax = plt.subplots(figsize=(6.9, 4.1), layout="constrained")
    positions = np.arange(len(labels))
    for y, points in zip(positions, deltas, strict=True):
        ax.hlines(y, points.min(), points.max(), color="#94a3b8", linewidth=1.5)
    for index, (seed, marker, color, offset) in enumerate(
        zip(
            SEEDS, ("o", "^", "s"), ("#1468a0", "#9b4d16", "#08785a"), (-0.14, 0, 0.14), strict=True
        )
    ):
        ax.scatter(
            deltas[:, index], positions + offset, marker=marker, color=color, label=str(seed)
        )
    ax.scatter(deltas.mean(axis=1), positions, marker="|", color="#151515", s=140, label="Średnia")
    ax.set_yticks(positions, labels)
    ax.set_ylim(len(labels) - 0.6, -0.4)
    ax.set_xlim(*limits)
    ax.axvline(0, color="#64748b", linewidth=1)
    ax.set_title("BiLSTM A i B · test · pary z tym samym seedem")
    ax.set_xlabel("Różnica macro-F1 (B minus A), p.p.")
    ax.grid(axis="x", alpha=0.24)
    fig.legend(title="Seed treningu", loc="outside lower center", ncols=4)
    fig.savefig(FIGURES / f"stage3_{dataset}_bilstm_a_b.png", dpi=170)
    plt.close(fig)


def main():
    """Generate the Transformer and BiLSTM figures for the web gallery."""
    plt.switch_backend("Agg")
    FIGURES.mkdir(exist_ok=True)

    transformer_runs = defaultdict(list)
    for dataset, run in verified_transformer_runs():
        transformer_runs[dataset].append(run)
    for dataset, runs in transformer_runs.items():
        _confusion_figure(dataset, runs)

    summary = json.loads((RESULTS / "bilstm_training_comparison.json").read_text())
    if summary["seeds"] != list(SEEDS):
        raise ValueError("Unexpected BiLSTM training seeds")
    pairs = summary["paired_architectures"]
    deltas = [100 * value for pair in pairs for value in pair["b_minus_a"]["f1_macro"]["seeds"]]
    limits = (min(0, min(deltas) - 2), max(1, max(deltas) + 2))
    for dataset in ("snli", "cdsc_e"):
        _paired_figure(dataset, [p for p in pairs if p["b"].startswith(dataset + "--")], limits)


if __name__ == "__main__":
    main()
