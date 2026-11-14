"""Describe stored completeness residuals on the exact shared 250-input cohorts."""

import json

import numpy as np

from common.config import PROJECT_ROOT
from common.runs import _write_json, fingerprint_files
from eval.transformer_ig_audit import PROTOCOL
from scripts.evaluate_transformer_ig_ablations import MODELS
from scripts.package_transformer_ig_audit import INPUTS


def main() -> None:
    """Summarize actual historical errors, without claiming word-vector convergence."""
    groups = []
    sources = []
    for dataset in MODELS:
        path = PROJECT_ROOT / INPUTS / f"{dataset}.json"
        sources.append(path)
        reference = json.loads(path.read_text())
        for seed, run in reference["runs"].items():
            rows = list(run["historical_ig_metadata"].values())
            if len(rows) != 250 or any(r["n_steps"] != 50 or r["score"] != "logit" for r in rows):
                raise ValueError("Expected 250 historical IG-50 logit records")
            errors = np.abs([r["convergence_delta"] for r in rows])
            relative = errors / np.maximum(
                np.abs([r["output_delta"] for r in rows]), PROTOCOL["relative_denominator_floor"]
            )
            passes = (errors <= PROTOCOL["absolute_tolerance"]["logit"]) & (
                relative <= PROTOCOL["relative_tolerance"]
            )
            groups.append(
                {
                    "dataset": dataset,
                    "seed": int(seed),
                    "n": len(rows),
                    "mean_absolute_error": float(errors.mean()),
                    "median_absolute_error": float(np.median(errors)),
                    "p95_absolute_error": float(np.quantile(errors, 0.95)),
                    "max_absolute_error": float(errors.max()),
                    "completeness_pass_n": int(passes.sum()),
                    "word_stability_checked": False,
                }
            )
    target = PROJECT_ROOT / "results/transformer_ig_historical_numerics.json"
    _write_json(
        target,
        {
            "scope": "historical_50_step_logit_common_250",
            "protocol": PROTOCOL,
            "groups": groups,
            "inputs": fingerprint_files(sources, PROJECT_ROOT),
        },
    )
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
