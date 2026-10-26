"""Publish the planned EN/PL model matrix without running training or evaluation."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import load_config
from common.experiments import ablation_grid, model_variants, training_jobs
from common.runs import ExperimentRun

logger = logging.getLogger(__name__)


def build_registry(config: dict[str, Any]) -> dict[str, Any]:
    """Describe planned variants, seed policies and candidate ablations.

    Args:
        config: Project protocol and method-family applicability declarations.

    Returns:
        JSON-ready planned registry. It does not claim checkpoints or results exist.

    Raises:
        ValueError: If method seeds are empty, invalid or repeated.
    """
    protocol = config["experiment_protocol"]
    seeds = protocol["method_seeds"]
    if (
        not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(seeds) != len(set(seeds))
    ):
        raise ValueError("Method seeds must be nonempty, nonnegative unique integers")
    variants = model_variants(config)
    jobs = training_jobs(config)
    grid = ablation_grid(config)
    try:
        ablation_grid(config, require_frozen=True)
        frozen = True
    except ValueError:
        frozen = False
    rows = []
    for variant in variants:
        methods = [
            {
                "method": m["id"],
                "method_seeds": seeds if m["id"] in protocol["stochastic_methods"] else [None],
            }
            for m in config["app"]["methods"]
            if variant.family in m["families"]
        ]
        rows.append({"variant_id": variant.variant_id, **asdict(variant), "methods": methods})
    return {
        "schema_version": 1,
        "protocol_id": protocol["id"],
        "status": "planned",
        "final_evaluation_allowed": frozen,
        "ablation_status": protocol["ablations"]["status"],
        "counts": {
            "variants": len(variants),
            "training_jobs": len(jobs),
            "ig_ablation_candidates": len(grid),
        },
        "variants": rows,
        "training_jobs": [j.to_dict() for j in jobs],
        "ig_ablation_candidates": grid,
        "notes": [
            "Jobs are planned definitions; training and validation selection are separate.",
            "XAI requires a checkpoint hash; deterministic methods have no method seed.",
            "Candidate IG axes require implementation and validation before final evaluation.",
            "All applicable methods are also compared on the shared slow cohort.",
        ],
    }


def main() -> None:
    """Write the registry with the existing versioned-run provenance mechanism."""
    config = load_config()
    report = build_registry(config)
    results = Path(config["paths"]["results"])
    with ExperimentRun(
        ROOT, results, "experiment_registry", config, [ROOT / "configs/config.yaml"]
    ) as run:
        path = run.directory / "experiment_registry.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        run.publish({path: results / path.name})
    logger.info("Planned registry: %s", report["counts"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
