"""Render the meeting 4 figures from saved results, without model inference."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.config import PROJECT_ROOT

OUT = PROJECT_ROOT / "report/prezentacje/spotkanie4/figures"
RESULTS = PROJECT_ROOT / "results/large"
COLORS = ("#00663c", "#a31b37", "#375c8b", "#8d5d16")


def _save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def _premise_drop() -> None:
    names = ("entailment", "neutral", "contradiction")
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3), sharey=True, layout="constrained")
    for i, (dataset, name) in enumerate((("snli", "SNLI"), ("cdsc_e", "CDSC-E"))):
        source = RESULTS / "premise_attribution_groups" / dataset / "by_label.json"
        groups = {g["group"]: g for g in json.loads(source.read_text())["groups"]}
        points = [groups[key]["mean_signed_drop"] for key in names]
        means = [r["estimate"] * 100 for r in points]
        lows = [m - r["lower"] * 100 for m, r in zip(means, points, strict=True)]
        highs = [r["upper"] * 100 - m for m, r in zip(means, points, strict=True)]
        labels = ("Wynikanie", "Neutralność", "Sprzeczność")
        axis = axes[i]
        axis.bar(range(3), means, yerr=[lows, highs], capsize=4, color=COLORS[i], alpha=0.85)
        axis.set_xticks(
            range(3), [f"{label}\nn = {groups[key]['n']}" for label, key in zip(labels, names)]
        )
        axis.set_title(name)
        axis.set_ylim(0, 105)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.24)
    axes[0].set_ylabel("Średni spadek prawdopodobieństwa (p.p.)")
    _save(fig, "podmiana-przeslanki")


def _completeness() -> None:
    source = PROJECT_ROOT / "web/public/xai-ig-ablations.json"
    datasets = json.loads(source.read_text())["datasets"]
    labels = {"sst2": "SST-2", "snli": "SNLI", "polemo2": "PolEmo2.0-IN", "cdsc_e": "CDSC-E"}
    fig, axis = plt.subplots(figsize=(8.4, 3.3), layout="constrained")
    for dataset, color in zip(datasets, COLORS, strict=True):
        rows = [
            c
            for c in dataset["conditions"]
            if c["id"] == "reference" or c["id"].startswith("n_steps:")
        ]
        rows.sort(key=lambda c: c["settings"]["n_steps"])
        axis.plot(
            [row["settings"]["n_steps"] for row in rows],
            [row["mean_abs_completeness_delta"] for row in rows],
            marker="o",
            label=labels[dataset["id"]],
            color=color,
            linewidth=2,
        )
    axis.set_yscale("log")
    axis.set_xticks([16, 32, 50, 64, 128])
    axis.set_xlabel("Liczba kroków całkowania")
    axis.set_ylabel("Średni bezwzględny błąd (logit)")
    axis.grid(alpha=0.22, which="both")
    axis.legend(ncols=2)
    _save(fig, "kroki-ig")


def main() -> None:
    """Build both figures for the Beamer deck."""
    OUT.mkdir(parents=True, exist_ok=True)
    _premise_drop()
    _completeness()


if __name__ == "__main__":
    main()
