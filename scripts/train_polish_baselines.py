"""Train and publish Polish TF-IDF baselines from verified prepared data."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.polish_training import train_polish_baselines
from common.config import load_config


def main(argv: list[str] | None = None) -> None:
    """Parse CLI options and train the selected Polish baselines.

    Args:
        argv: Optional CLI argument list; defaults to process arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("polemo2", "cdsc_e"), required=True)
    parser.add_argument("--config", type=Path, help="Optional project config file")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    run_id = train_polish_baselines(config, args.dataset)
    print(f"Completed {args.dataset} TF-IDF training: {run_id}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
