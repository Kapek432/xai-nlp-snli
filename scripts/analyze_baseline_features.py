"""Per-class TF-IDF+LR coefficient analysis for SST-2 and SNLI (presentation)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.tfidf_lr import TfidfLogRegBaseline
from common.config import load_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("analyze_baseline_features")

TOP_K = 15


def _pairs_to_records(pairs: list[tuple[str, float]]) -> list[dict[str, object]]:
    return [{"feature": name, "weight": weight} for name, weight in pairs]


def _strip_segment(name: str) -> tuple[str, str | None]:
    if name.startswith("premise__"):
        return name.removeprefix("premise__"), "premise"
    if name.startswith("hypothesis__"):
        return name.removeprefix("hypothesis__"), "hypothesis"
    return name, None


def _segment_share(
    pairs: list[tuple[str, float]],
    *,
    top_n: int | None = 50,
) -> dict[str, float]:
    """Compute each segment share of absolute LR coefficient mass.

    Args:
        pairs: Feature-name and coefficient pairs with segment prefixes.
        top_n: Maximum number of strongest coefficients, or all if None.

    Returns:
        Premise, hypothesis and other shares of total absolute weight.
    """
    ranked = pairs
    if top_n is not None:
        ranked = sorted(pairs, key=lambda item: abs(item[1]), reverse=True)[:top_n]
    totals = {"premise": 0.0, "hypothesis": 0.0, "other": 0.0}
    for name, weight in ranked:
        _, segment = _strip_segment(name)
        key = segment if segment in totals else "other"
        totals[key] += abs(weight)
    mass = sum(totals.values()) or 1.0
    return {key: value / mass for key, value in totals.items()}


def _analyze_model(model: TfidfLogRegBaseline, *, top_k: int = TOP_K) -> dict[str, Any]:
    classes: dict[str, Any] = {}
    for class_index, label in sorted(model.label_names.items()):
        signed = model.signed_top_coefficients(class_index=class_index, top_k=top_k)
        abs_top = model.top_coefficients(class_index=class_index, top_k=top_k)
        entry: dict[str, Any] = {
            "class_index": class_index,
            "supports_class": _pairs_to_records(signed["positive"]),
            "against_class": _pairs_to_records(signed["negative"]),
            "top_abs": _pairs_to_records(abs_top),
        }
        if model.input_mode == "pair":
            weights = model.class_weights(class_index=class_index)
            entry["segment_abs_share_top50"] = _segment_share(weights, top_n=50)
            entry["segment_abs_share_all"] = _segment_share(weights, top_n=None)
            # Separate top supports from each segment
            for segment in ("premise", "hypothesis"):
                seg_pairs = [
                    (_strip_segment(name)[0], weight)
                    for name, weight in weights
                    if name.startswith(f"{segment}__")
                ]
                pos = sorted(
                    [item for item in seg_pairs if item[1] > 0],
                    key=lambda item: item[1],
                    reverse=True,
                )[:top_k]
                neg = sorted(
                    [item for item in seg_pairs if item[1] < 0],
                    key=lambda item: item[1],
                )[:top_k]
                entry[f"{segment}_supports"] = _pairs_to_records(pos)
                entry[f"{segment}_against"] = _pairs_to_records(neg)
        classes[label] = entry
    return {
        "mode": model.mode,
        "label_names": model.label_names,
        "classes": classes,
    }


def _plot_signed_bars(
    *,
    title: str,
    supports: list[dict[str, object]],
    against: list[dict[str, object]],
    out_path: Path,
    top_n: int = 12,
) -> None:
    supports = supports[:top_n]
    against = against[:top_n]
    # Show against (left/negative) then supports (right/positive) in one horizontal chart.
    features = [str(item["feature"]) for item in against[::-1]] + [
        str(item["feature"]) for item in supports[::-1]
    ]
    weights = [float(item["weight"]) for item in against[::-1]] + [
        float(item["weight"]) for item in supports[::-1]
    ]
    colors = ["#E45756" if w < 0 else "#54A24B" for w in weights]

    fig_h = max(4.5, 0.28 * len(features) + 1.2)
    fig, ax = plt.subplots(figsize=(8.5, fig_h))
    ax.barh(features, weights, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("współczynnik LR (TF-IDF feature)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_segment_share(
    report: dict[str, Any],
    out_path: Path,
    *,
    dataset_title: str = "SNLI",
) -> None:
    """Plot segment shares for the strongest and all class coefficients.

    Args:
        report: Class-level coefficient analysis.
        out_path: Destination image file.
        dataset_title: Dataset name used in the figure title.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, title in (
        (axes[0], "segment_abs_share_top50", "Top-50 |w|"),
        (axes[1], "segment_abs_share_all", "Cały słownik |w|"),
    ):
        rows = []
        for label, block in report["classes"].items():
            share = block[key]
            rows.append(
                {
                    "class": label,
                    "premise": share.get("premise", 0.0),
                    "hypothesis": share.get("hypothesis", 0.0),
                }
            )
        frame = pd.DataFrame(rows).set_index("class")
        frame.plot(kind="bar", color=["#4C78A8", "#F58518"], ax=ax, legend=False)
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("")
        plt.setp(ax.get_xticklabels(), rotation=0)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
    axes[0].set_ylabel("Udział |w|")
    axes[1].legend(["premise", "hypothesis"], title="segment", loc="upper right")
    fig.suptitle(f"{dataset_title} para TF-IDF+LR: premisa vs hipoteza w wagach", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _write_notes(report: dict[str, Any]) -> dict[str, list[str]]:
    """Derive short presentation notes from class-level coefficient analysis.

    Args:
        report: Model analyses keyed by their identifiers.

    Returns:
        Lists of notes grouped by model.
    """
    notes: dict[str, list[str]] = {}
    sst2 = report["sst2_tfidf_lr"]["classes"]
    pos = [item["feature"] for item in sst2["positive"]["supports_class"][:5]]
    neg = [item["feature"] for item in sst2["negative"]["supports_class"][:5]]
    notes["sst2"] = [
        f"Klasa positive — top wsparcia: {', '.join(map(str, pos))}.",
        f"Klasa negative — top wsparcia: {', '.join(map(str, neg))}.",
        "Współczynniki LR × TF-IDF dają dokładną ważność cechy (punkt odniesienia RQ2).",
    ]

    hyp = report["snli_hypothesis_only_tfidf_lr"]["classes"]
    notes["snli_hypothesis_only"] = []
    for label in ("entailment", "neutral", "contradiction"):
        top = [str(item["feature"]) for item in hyp[label]["supports_class"][:6]]
        notes["snli_hypothesis_only"].append(f"{label}: {', '.join(top)}")
    notes["snli_hypothesis_only"].append(
        "Te leksemy to kandydaci na artefakty adnotacji; skuteczność modelu tylko na "
        "hipotezie należy odczytać z aktualnego baseline_metrics.csv."
    )

    pair = report["snli_tfidf_lr"]["classes"]
    notes["snli_pair"] = []
    for label, block in pair.items():
        top = block["segment_abs_share_top50"]
        all_share = block["segment_abs_share_all"]
        notes["snli_pair"].append(
            f"{label}: top-50 -> H={top['hypothesis']:.2f} / P={top['premise']:.2f}; "
            f"cały słownik -> H={all_share['hypothesis']:.2f} / P={all_share['premise']:.2f}."
        )
    notes["snli_pair"].append(
        "Udziały powyżej opisują wagi cech każdego segmentu. Nie dowodzą, że model "
        "pomija przesłankę w konkretnym przykładzie; wymaga to osobnego testu interwencyjnego."
    )
    return notes


def main() -> None:
    """Analyze signed LR coefficients and publish feature plots and notes."""
    config = load_config()
    models_dir = Path(config["paths"]["models"]) / "baselines"
    results_dir = Path(config["paths"]["results"])
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "sst2_tfidf_lr": models_dir / "sst2_tfidf_lr.joblib",
        "snli_tfidf_lr": models_dir / "snli_tfidf_lr.joblib",
        "snli_hypothesis_only_tfidf_lr": models_dir / "snli_hypothesis_only_tfidf_lr.joblib",
    }
    report: dict[str, Any] = {"top_k": TOP_K, "method": "logistic_regression_coefficients"}
    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run scripts/train_baselines.py first")
        model = TfidfLogRegBaseline.load(path)
        logger.info("Analyzing %s", key)
        report[key] = _analyze_model(model, top_k=TOP_K)

    report["slide_notes"] = _write_notes(report)

    out_json = results_dir / "feature_importance_analysis.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Wrote %s", out_json)

    # SST-2 figures (one per class)
    for label in ("positive", "negative"):
        block = report["sst2_tfidf_lr"]["classes"][label]
        _plot_signed_bars(
            title=f"SST-2 TF-IDF+LR — cechy wpływające na klasę «{label}»",
            supports=block["supports_class"],
            against=block["against_class"],
            out_path=figures_dir / f"sst2_class_features_{label}.png",
        )

    # SNLI hyp-only (artefacts) — one panel per class
    for label in ("entailment", "neutral", "contradiction"):
        block = report["snli_hypothesis_only_tfidf_lr"]["classes"][label]
        _plot_signed_bars(
            title=f"SNLI hyp-only — cechy wpływające na «{label}»",
            supports=block["supports_class"],
            against=block["against_class"],
            out_path=figures_dir / f"snli_hyponly_class_features_{label}.png",
        )

    # SNLI pair: segment share + hypothesis-side supports for contradiction/entailment
    _plot_segment_share(
        report["snli_tfidf_lr"],
        figures_dir / "snli_pair_segment_weight_share.png",
    )
    for label in ("entailment", "contradiction", "neutral"):
        block = report["snli_tfidf_lr"]["classes"][label]
        _plot_signed_bars(
            title=f"SNLI para — hipoteza: wpływ na «{label}»",
            supports=block["hypothesis_supports"],
            against=block["hypothesis_against"],
            out_path=figures_dir / f"snli_pair_hypothesis_features_{label}.png",
        )

    # Flat CSV for quick tables on slides
    rows: list[dict[str, object]] = []
    for model_key in paths:
        for label, block in report[model_key]["classes"].items():
            for kind in ("supports_class", "against_class"):
                for rank, item in enumerate(block[kind], start=1):
                    rows.append(
                        {
                            "model": model_key,
                            "class": label,
                            "direction": "supports" if kind.startswith("supports") else "against",
                            "rank": rank,
                            "feature": item["feature"],
                            "weight": item["weight"],
                        }
                    )
    csv_path = results_dir / "feature_importance_top.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    logger.info("Wrote %s and figures under %s", csv_path, figures_dir)


if __name__ == "__main__":
    main()
