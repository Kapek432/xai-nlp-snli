"""Prepare SST-2 and SNLI splits and inspect e-SNLI highlights."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import load_config
from common.seed import set_seed
from data_io.snli import load_snli_splits, write_esnli_highlight_report
from data_io.sst2 import load_sst2_splits

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("prepare_data")


def main() -> None:
    """Prepare SST-2/SNLI splits and write an e-SNLI highlight report."""
    config = load_config()
    seed = int(config["seed"])
    set_seed(seed)
    processed_dir = Path(config["paths"]["data_processed"])

    load_sst2_splits(
        val_fraction_from_train=float(config["data"]["sst2"]["val_fraction_from_train"]),
        seed=seed,
        processed_dir=processed_dir,
    )

    report = write_esnli_highlight_report(processed_dir / "esnli_highlights.json")
    logger.info("e-SNLI highlight report: has_highlights=%s", report["has_highlights"])

    snli_cfg = config["data"]["snli"]
    load_snli_splits(
        explain_subset_size=int(snli_cfg["explain_subset_size"]),
        train_subset_size=snli_cfg.get("train_subset_size", 50_000),
        seed=seed,
        drop_unlabeled=bool(snli_cfg.get("drop_unlabeled", True)),
        processed_dir=processed_dir,
    )
    logger.info("Data preparation finished")


if __name__ == "__main__":
    main()
