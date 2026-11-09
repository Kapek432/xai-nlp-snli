"""Export verified premise-intervention summaries for the web dashboard."""

from __future__ import annotations

import json
import math
from pathlib import Path

from common.config import PROJECT_ROOT, load_config
from common.runs import _write_json
from eval.xai_figure_data import fingerprint
from eval.xai_plan import plan_jobs

DATASETS = {"snli": ("SNLI", "DistilBERT"), "cdsc_e": ("CDSC-E", "HerBERT")}
GROUPS = {"all", "lower", "higher"}


def _interval(value: dict | None, minimum: float, maximum: float) -> dict | None:
    if value is None:
        return None
    estimate, lower, upper = (value[key] for key in ("estimate", "lower", "upper"))
    if (
        not all(math.isfinite(x) and minimum <= x <= maximum for x in (estimate, lower, upper))
        or lower > upper
    ):
        raise ValueError("Invalid interval in premise-artifact summary")
    return dict(estimate=estimate, lower=lower, upper=upper)


def _dataset(root: Path, dataset: str, title: str, model: str) -> dict:
    path = root / "large/premise_attribution_groups" / dataset
    source = path / "summary.json"
    manifest = json.loads((path / "premise_attribution_groups_run.json").read_text())
    identity = fingerprint(source)
    if (
        manifest["kind"] != "premise_attribution_groups"
        or manifest["status"] != "completed"
        or manifest["outputs"]["summary.json"] != identity
    ):
        raise ValueError(f"Expected a verified group summary for {dataset}")
    data = json.loads(source.read_text())
    settings = manifest["config"]["premise_attribution_groups"]
    if (
        data["dataset"] != dataset
        or any(data[key] != settings[key] for key in ("dataset", "bootstrap", "confidence_cutoff"))
        or data["bootstrap"]["confidence"] != 0.95
        or not 0 <= data["confidence_cutoff"] <= 1
    ):
        raise ValueError(f"Unexpected bootstrap settings for {dataset}")
    sizes = {row["group"]: row["n"] for row in data["groups"]}
    if (
        len(data["groups"]) != len(GROUPS)
        or sizes.keys() != GROUPS
        or sizes["all"] != 250
        or sizes["lower"] + sizes["higher"] != sizes["all"]
    ):
        raise ValueError(f"Unexpected confidence groups for {dataset}")

    expected = {
        (group, task["method"], task["method_seed"])
        for group in GROUPS
        for task in plan_jobs(dataset, "all")
        if task["training_seed"] == 42
    }
    if (
        len(data["conditions"]) != len(expected)
        or {(row["group"], row["method"], row["method_seed"]) for row in data["conditions"]}
        != expected
    ):
        raise ValueError(f"Incomplete artifact analysis for {dataset}")

    return {
        "id": dataset,
        "title": title,
        "model": model,
        "source": {"path": str(source.relative_to(PROJECT_ROOT)), **identity},
        "confidence_cutoff": data["confidence_cutoff"],
        "groups": [
            {
                **{key: row[key] for key in ("group", "n", "label_counts")},
                "hypothesis_only_accuracy": _interval(row["hypothesis_only_accuracy"], 0, 1),
                "transformer_accuracy": _interval(row["transformer_accuracy"], 0, 1),
                "mean_signed_drop": _interval(row["mean_signed_drop"], -1, 1),
            }
            for row in data["groups"]
        ],
        "conditions": [
            {
                **{key: row[key] for key in ("group", "method", "method_seed", "n")},
                "mean_hypothesis_mass": _interval(row["mean_hypothesis_mass"], 0, 1),
                "spearman_signed_drop": _interval(row["spearman_signed_drop"], -1, 1),
            }
            for row in data["conditions"]
        ],
    }


def main() -> None:
    """Validate and publish the two dataset summaries."""
    root = Path(load_config()["paths"]["results"])
    datasets = [_dataset(root, dataset, *labels) for dataset, labels in DATASETS.items()]
    _write_json(PROJECT_ROOT / "web/public/xai-premise-artifacts.json", datasets)


if __name__ == "__main__":
    main()
