"""Build versioned, nested XAI cohorts from local prepared data, without downloads."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import load_config
from common.tasks import DATASETS
from data_io.explain_subsets import load_explain_subsets, prepare_explain_subsets

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Prepare selected cohorts using configured sizes and immutable destinations.

    Args:
        argv: Optional command-line arguments, primarily for tests.
    """
    config = load_config()
    defaults = config["explain"]["subsets"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    parser.add_argument("--source", type=Path, default=Path(config["paths"]["data_processed"]))
    parser.add_argument("--output", type=Path, default=Path(config["paths"]["explain_subsets"]))
    parser.add_argument("--full-size", type=int, default=defaults["full_size"])
    parser.add_argument("--slow-size", type=int, default=defaults["slow_size"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    args = parser.parse_args(argv)
    selected = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for dataset_id in selected:
        destination = prepare_explain_subsets(
            args.source / dataset_id,
            dataset_id,
            args.output,
            full_size=args.full_size,
            slow_size=args.slow_size,
            seed=args.seed,
            preserve_existing=dataset_id in defaults["preserve_existing"],
        )
        full, slow, _ = load_explain_subsets(destination)
        logger.info("%s: full=%d slow=%d -> %s", dataset_id, len(full), len(slow), destination)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
