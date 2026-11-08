"""Bootstrap committed explanation results without loading models or regenerating XAI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import load_config
from eval.explanation_statistics import analyze_jobs


def main(argv: list[str] | None = None) -> dict:
    """Publish per-job conditional CIs and explicitly requested paired contrasts.

    Args:
        argv: Optional command-line arguments.

    Returns:
        Versioned report, with its artifact path printed in a compact status line.
    """
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--job",
        type=Path,
        action="append",
        required=True,
        help="Job directory or experiment ID; repeat for multiple jobs",
    )
    parser.add_argument(
        "--pair",
        type=Path,
        nargs=2,
        action="append",
        default=[],
        metavar=("LEFT", "RIGHT"),
        help="Both conditions must also be listed with --job",
    )
    parser.add_argument(
        "--intersection",
        action="store_true",
        help="Explicit paired intersection, reporting all excluded IDs",
    )
    parser.add_argument("--allow-diagnostic", action="store_true")
    parser.add_argument("--resamples", type=int, default=config["eval"]["bootstrap"]["n_resamples"])
    parser.add_argument(
        "--confidence", type=float, default=config["eval"]["bootstrap"]["confidence"]
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config["seed"],
        help="Bootstrap RNG seed, not a training/method seed",
    )
    parser.add_argument("--results-dir", type=Path, default=Path(config["paths"]["results"]))
    args = parser.parse_args(argv)

    def resolve(path):
        if path.exists():
            return path.resolve()
        return Path(config["paths"]["results"]) / "experiments" / path

    jobs = [resolve(path) for path in args.job]
    pairs = [(resolve(a), resolve(b)) for a, b in args.pair]
    report = analyze_jobs(
        ROOT,
        args.results_dir,
        config,
        jobs,
        pairs=pairs,
        intersection=args.intersection,
        n_resamples=args.resamples,
        confidence=args.confidence,
        seed=args.seed,
        allow_diagnostic=args.allow_diagnostic,
    )
    output = args.results_dir.resolve() / "statistics" / report["analysis_id"] / "statistics.json"
    print(
        json.dumps(
            {
                "analysis_id": report["analysis_id"],
                "run_id": report["run_id"],
                "scope": report["scope"],
                "n_jobs": len(report["jobs"]),
                "n_comparisons": len(report["comparisons"]),
                "output": str(output),
            }
        )
    )
    return report


if __name__ == "__main__":
    main()
