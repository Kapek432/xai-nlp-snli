"""Summarize NLI premise interventions by confidence and gold label."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from common.config import PROJECT_ROOT, load_config
from common.runs import ExperimentRun
from common.tasks import get_dataset
from eval.bootstrap import bootstrap_mean
from eval.xai_figure_data import fingerprint
from scripts.analyze_premise_attributions import MODELS

BOOTSTRAP = {"n_resamples": 1000, "confidence": 0.95, "seed": 42}


def correlation_interval(frame: pd.DataFrame) -> dict | None:
    """Bootstrap Spearman's rho by sampling paired rows and reranking each draw."""
    x = frame.hypothesis_mass.to_numpy()
    y = frame.delta_prem.to_numpy()
    if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return None
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    draws = rng.integers(0, len(x), size=(BOOTSTRAP["n_resamples"], len(x)))
    rank_x = rankdata(x[draws], axis=1)
    rank_y = rankdata(y[draws], axis=1)
    rank_x -= rank_x.mean(axis=1, keepdims=True)
    rank_y -= rank_y.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(rank_x, axis=1) * np.linalg.norm(rank_y, axis=1)
    valid = denominator > 0
    samples = np.sum(rank_x[valid] * rank_y[valid], axis=1) / denominator[valid]
    alpha = (1 - BOOTSTRAP["confidence"]) / 2
    bounds = np.quantile(samples, [alpha, 1 - alpha]).tolist() if len(samples) else [None, None]
    return {
        "estimate": float(spearmanr(x, y).statistic),
        "lower": bounds[0],
        "upper": bounds[1],
        "valid_resamples": int(valid.sum()),
    }


def _mean_interval(values: list) -> dict | None:
    if len(values) >= 2:
        return bootstrap_mean(values, **BOOTSTRAP)
    if values:
        return {"estimate": float(values[0]), "lower": None, "upper": None, "n": 1}
    return None


def _summaries(subsets: Iterable[tuple[str, pd.DataFrame]]) -> dict:
    group_summaries = []
    conditions = []
    for group_name, subset in subsets:
        unique = subset.drop_duplicates("example_id")
        group_summaries.append(
            {
                "group": group_name,
                "n": len(unique),
                "label_counts": {str(k): int(v) for k, v in unique.label.value_counts().items()},
                "hypothesis_only_accuracy": _mean_interval(unique.correct.tolist()),
                "transformer_accuracy": _mean_interval(
                    (unique.swap_target == unique.label).tolist()
                ),
                "mean_signed_drop": _mean_interval(unique.delta_prem.tolist()),
            }
        )
        for (method, seed), condition in subset.groupby(["method", "method_seed"], dropna=False):
            usable = condition[condition.target_matches & condition.hypothesis_mass.notna()]
            conditions.append(
                {
                    "group": group_name,
                    "method": method,
                    "method_seed": None if pd.isna(seed) else int(seed),
                    "n": len(usable),
                    "mean_hypothesis_mass": _mean_interval(usable.hypothesis_mass.tolist()),
                    "spearman_signed_drop": correlation_interval(usable),
                }
            )

    return {"groups": group_summaries, "conditions": conditions}


def summarize(dataset: str) -> Path:
    """Publish intervals for confidence groups and gold labels from verified runs."""
    config = load_config()
    root = PROJECT_ROOT
    results = Path(config["paths"]["results"]) / "large"
    joined_dir = results / "premise_attributions" / dataset
    swap_dir = results / "premise_sensitivity" / dataset
    joined_file, swap_file = joined_dir / "records.csv", swap_dir / "records.csv"
    joined_manifest = joined_dir / "premise_attributions_run.json"
    swap_manifest = swap_dir / "premise_sensitivity_run.json"
    joined = json.loads(joined_manifest.read_text())
    swaps = json.loads(swap_manifest.read_text())
    if (
        joined["status"] != "completed"
        or swaps["status"] != "completed"
        or swaps["config"]["premise_sensitivity"]["dataset"] != dataset
        or swaps["config"]["premise_sensitivity"]["smoke"]
        or joined["config"]["premise_attributions"]["dataset"] != dataset
        or joined["outputs"]["records.csv"] != fingerprint(joined_file)
        or swaps["outputs"]["records.csv"] != fingerprint(swap_file)
        or any(
            joined["inputs"].get(str(path.relative_to(root))) != fingerprint(path)
            for path in (swap_manifest, swap_file)
        )
    ):
        raise ValueError("Expected intact matched records and their original intervention run")

    rows = pd.read_csv(joined_file)
    intervention = pd.read_csv(swap_file)
    control = intervention.loc[
        intervention.model_id == f"tfidf_{dataset}_hypothesis",
        ["example_id", "label", "original_class", "original_probability"],
    ].rename(columns={"original_class": "control_class", "original_probability": "confidence"})
    if (
        not control.example_id.is_unique
        or set(control.example_id) != set(rows.example_id)
        or not control.confidence.between(0, 1).all()
    ):
        raise ValueError("Hypothesis-only control does not cover the matched cohort")
    cutoff = float(control.confidence.median())
    control["confidence_group"] = np.where(control.confidence >= cutoff, "higher", "lower")
    control["correct"] = control.control_class == control.label
    rows = rows.merge(control, on=["example_id", "label"], how="left", validate="many_to_one")
    if rows.confidence_group.isna().any() or set(control.confidence_group) != {"lower", "higher"}:
        raise ValueError("Labels differ or confidence groups are empty")

    groups = _summaries([("all", rows), *rows.groupby("confidence_group")])
    labels = get_dataset(dataset).label_names
    if not set(rows.label).issubset(labels):
        raise ValueError("Unexpected gold label in matched records")
    by_label = _summaries((labels[label], subset) for label, subset in rows.groupby("label"))

    output = results / "premise_attribution_groups" / dataset
    settings = {"dataset": dataset, "bootstrap": BOOTSTRAP, "confidence_cutoff": cutoff}
    with ExperimentRun(
        root,
        output,
        "premise_attribution_groups",
        {**config, "premise_attribution_groups": settings},
        [joined_manifest, joined_file, swap_manifest, swap_file],
    ) as run:
        publications = {}
        for name, summary in (("summary.json", groups), ("by_label.json", by_label)):
            artifact = run.directory / name
            artifact.write_text(
                json.dumps({**settings, **summary}, indent=2, allow_nan=False) + "\n"
            )
            publications[artifact] = output / name
        run.publish(publications)
    return output / "summary.json"


def main() -> None:
    """Summarize one dataset's matched intervention records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=MODELS)
    print(summarize(parser.parse_args().dataset), flush=True)


if __name__ == "__main__":
    main()
