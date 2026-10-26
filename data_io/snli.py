"""SNLI / e-SNLI loading, subsetting, and highlight availability check."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from data_io.sst2 import _save_splits

logger = logging.getLogger(__name__)

LABEL_NAMES = {0: "entailment", 1: "neutral", 2: "contradiction"}
SNLI_DATASET = "stanfordnlp/snli"
# Classic Hub id ``esnli`` relies on a removed dataset script.
# ERASER packaging keeps token highlights as evidence spans.
ESNLI_HIGHLIGHT_DATASET = "niurl/eraser_esnli"


def inspect_esnli_highlights() -> dict[str, Any]:
    """Inspect whether an available e-SNLI packaging exposes word highlights.

    Returns:
        Report with feature names, sample keys, and a boolean ``has_highlights``.
    """
    logger.info("Inspecting e-SNLI highlights via %s", ESNLI_HIGHLIGHT_DATASET)
    dataset = load_dataset(ESNLI_HIGHLIGHT_DATASET, split="val[:8]")
    features = {name: str(feature) for name, feature in dataset.features.items()}
    sample = dataset[0]
    sample_keys = list(sample.keys())
    has_highlights = (
        "premise_evidence_span" in sample_keys and "hypothesis_evidence_span" in sample_keys
    )

    report = {
        "dataset": ESNLI_HIGHLIGHT_DATASET,
        "legacy_esnli_note": (
            "Hub id 'esnli' is no longer loadable (dataset scripts removed). "
            "Highlights are available in the ERASER packaging."
        ),
        "features": features,
        "sample_keys": sample_keys,
        "has_highlights": has_highlights,
        "sample_preview": {
            "premise": sample.get("premise"),
            "hypothesis": sample.get("hypothesis"),
            "classification": sample.get("classification"),
            "premise_evidence_span": sample.get("premise_evidence_span"),
            "hypothesis_evidence_span": sample.get("hypothesis_evidence_span"),
        },
    }
    logger.info(
        "e-SNLI has_highlights=%s dataset=%s keys=%s",
        has_highlights,
        ESNLI_HIGHLIGHT_DATASET,
        sample_keys,
    )
    return report


def load_snli_splits(
    *,
    explain_subset_size: int = 1000,
    train_subset_size: int | None = 50_000,
    seed: int = 42,
    drop_unlabeled: bool = True,
    processed_dir: Path | str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load SNLI and build fixed subsets for training and explanations.

    Drops examples with ``label == -1`` when ``drop_unlabeled`` is True.
    ``test_explain`` is a stratified subset of the official test split used for
    explanations. ``train`` may be subsampled for faster baseline experiments.

    Args:
        explain_subset_size: Size of the stratified explanation test subset.
        train_subset_size: Optional max training examples (stratified). ``None`` keeps all.
        seed: Random seed for subsetting.
        drop_unlabeled: Whether to drop unlabeled SNLI pairs.
        processed_dir: If set, write parquet splits and JSON summary.

    Returns:
        Frames ``train``, ``val``, ``test``, ``test_explain`` with columns
        ``premise``, ``hypothesis``, ``label``.
    """
    logger.info("Loading %s from Hugging Face Datasets", SNLI_DATASET)
    dataset = load_dataset(SNLI_DATASET)

    def to_frame(split_name: str) -> pd.DataFrame:
        split = dataset[split_name]
        frame = pd.DataFrame(
            {
                "premise": split["premise"],
                "hypothesis": split["hypothesis"],
                "label": split["label"],
            }
        )
        if drop_unlabeled:
            before = len(frame)
            frame = frame[frame["label"] != -1].reset_index(drop=True)
            logger.info(
                "SNLI %s: dropped unlabeled %d -> %d",
                split_name,
                before - len(frame),
                len(frame),
            )
        return frame

    train_full = to_frame("train")
    val = to_frame("validation")
    test_full = to_frame("test")

    if train_subset_size is not None and len(train_full) > train_subset_size:
        train, _ = train_test_split(
            train_full,
            train_size=train_subset_size,
            random_state=seed,
            stratify=train_full["label"],
        )
        train = train.reset_index(drop=True)
    else:
        train = train_full

    explain_size = min(explain_subset_size, len(test_full))
    test_explain, _ = train_test_split(
        test_full,
        train_size=explain_size,
        random_state=seed,
        stratify=test_full["label"],
    )
    test_explain = test_explain.reset_index(drop=True)

    splits = {
        "train": train,
        "val": val,
        "test": test_full,
        "test_explain": test_explain,
    }
    for name, frame in splits.items():
        logger.info(
            "SNLI %-12s n=%d class_counts=%s",
            name,
            len(frame),
            frame["label"].value_counts().sort_index().to_dict(),
        )

    if processed_dir is not None:
        _save_splits(
            splits,
            Path(processed_dir) / "snli",
            task="snli",
            seed=seed,
            extra_meta={
                "source": SNLI_DATASET,
                "train_subset_size": train_subset_size,
                "explain_subset_size": explain_size,
                "highlight_source": ESNLI_HIGHLIGHT_DATASET,
            },
        )

    return splits


def write_esnli_highlight_report(path: Path | str) -> dict[str, Any]:
    """Inspect e-SNLI highlight availability and save the report as JSON.

    Args:
        path: Destination JSON file; parent directories are created as needed.

    Returns:
        The same highlight-availability report written to disk.
    """
    report = inspect_esnli_highlights()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
