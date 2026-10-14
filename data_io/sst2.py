"""SST-2 (GLUE) loading with a reproducible train/val/test split."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

LABEL_NAMES = {0: "negative", 1: "positive"}


def load_sst2_splits(
    *,
    val_fraction_from_train: float = 0.1,
    seed: int = 42,
    processed_dir: Path | str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load SST-2 and build train/val/test splits for local evaluation.

    GLUE hides official test labels, so the GLUE validation set (872 sentences)
    is used as ``test``. A stratified slice of the GLUE train set becomes
    ``val``; the remainder is ``train``.

    Args:
        val_fraction_from_train: Fraction of GLUE train reserved for validation.
        seed: Random seed for the train/val split.
        processed_dir: If set, write parquet splits and a JSON summary here.

    Returns:
        Mapping with keys ``train``, ``val``, ``test``. Each frame has columns
        ``text`` and ``label``.
    """
    logger.info("Loading GLUE SST-2 from Hugging Face Datasets (nyu-mll/glue)")
    dataset = load_dataset("nyu-mll/glue", "sst2")

    train_full = pd.DataFrame(
        {
            "text": dataset["train"]["sentence"],
            "label": dataset["train"]["label"],
        }
    )
    test = pd.DataFrame(
        {
            "text": dataset["validation"]["sentence"],
            "label": dataset["validation"]["label"],
        }
    )

    train, val = train_test_split(
        train_full,
        test_size=val_fraction_from_train,
        random_state=seed,
        stratify=train_full["label"],
    )
    splits = {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }

    for name, frame in splits.items():
        logger.info(
            "SST-2 %-5s n=%d class_counts=%s",
            name,
            len(frame),
            frame["label"].value_counts().sort_index().to_dict(),
        )

    if processed_dir is not None:
        _save_splits(splits, Path(processed_dir) / "sst2", task="sst2", seed=seed)

    return splits


def _save_splits(
    splits: dict[str, pd.DataFrame],
    out_dir: Path,
    *,
    task: str,
    seed: int,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"task": task, "seed": seed, "splits": {}}
    if extra_meta:
        summary.update(extra_meta)

    for name, frame in splits.items():
        path = out_dir / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        summary["splits"][name] = {
            "path": str(path),
            "n": int(len(frame)),
            "class_counts": {
                str(key): int(value)
                for key, value in frame["label"].value_counts().sort_index().items()
            },
        }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Wrote %s splits to %s", task, out_dir)
