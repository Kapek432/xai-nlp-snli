"""Prepare one pinned Polish dataset without touching English artifacts."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import load_config
from data_io.cdsc_e import load_cdsc_e_splits
from data_io.polemo2 import load_polemo2_splits


def main(argv: list[str] | None = None) -> None:
    """Parse CLI options and prepare the selected pinned Polish dataset.

    Args:
        argv: Optional CLI argument list; defaults to process arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("polemo2", "cdsc_e"), default="polemo2")
    parser.add_argument("--revision", help="Full 40-character Hub dataset commit SHA")
    parser.add_argument(
        "--output", type=Path, help="Processed data root; existing datasets are refused"
    )
    parser.add_argument(
        "--premise-column",
        choices=("sentence_A", "sentence_B"),
        help="CDSC-E only: premise column selected after auditing source direction",
    )
    args = parser.parse_args(argv)
    config = load_config()
    data_config = config["data"][args.dataset]
    revision = args.revision or data_config.get("revision")
    if not revision:
        parser.error(
            "Specify --revision with a pinned Hub commit SHA (or set data.<dataset>.revision)"
        )
    if args.dataset == "cdsc_e" and not args.premise_column:
        parser.error("CDSC-E requires --premise-column after auditing the source direction")
    if args.dataset != "cdsc_e" and args.premise_column:
        parser.error("--premise-column applies only to CDSC-E")
    options = {
        "revision": revision,
        "seed": int(config["seed"]),
        "explain_subset_size": int(data_config["explain_subset_size"]),
        "slow_subset_size": int(data_config["slow_subset_size"]),
        "processed_dir": args.output or Path(config["paths"]["data_processed"]),
    }
    try:
        if args.dataset == "polemo2":
            splits = load_polemo2_splits(**options)
        else:
            splits = load_cdsc_e_splits(**options, premise_column=args.premise_column)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    for name, frame in splits.items():
        print(
            f"{args.dataset} {name}: n={len(frame)}, classes={frame.label.value_counts().to_dict()}"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
