"""Resolve curated and sampled baseline explanation examples from config."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def sample_sst2_texts(
    frame: pd.DataFrame,
    *,
    n: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample SST-2 examples for baseline explanations.

    Args:
        frame: Labeled dataframe to sample.
        n: Maximum example count; nonpositive values return an empty list.
        seed: Seed used for dataframe sampling.

    Returns:
        Example records with source information, model inputs and gold labels.
    """
    if n <= 0 or frame.empty:
        return []
    take = min(n, len(frame))
    sampled = frame.sample(n=take, random_state=seed)
    return [
        {
            "source": "test_sample",
            "text": str(row["text"]),
            "gold_label": int(row["label"]),
        }
        for _, row in sampled.iterrows()
    ]


def sample_snli_pairs(
    frame: pd.DataFrame,
    *,
    n: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample SNLI examples for baseline explanations.

    Args:
        frame: Labeled dataframe to sample.
        n: Maximum example count; nonpositive values return an empty list.
        seed: Seed used for dataframe sampling.

    Returns:
        Example records with source information, model inputs and gold labels.
    """
    if n <= 0 or frame.empty:
        return []
    take = min(n, len(frame))
    sampled = frame.sample(n=take, random_state=seed)
    return [
        {
            "source": "test_sample",
            "premise": str(row["premise"]),
            "hypothesis": str(row["hypothesis"]),
            "gold_label": int(row["label"]),
        }
        for _, row in sampled.iterrows()
    ]


def resolve_sst2_examples(
    config: dict[str, Any],
    splits: dict[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    """Combine curated SST-2 texts with configured evaluation samples.

    Args:
        config: Project configuration containing baseline example settings.
        splits: Prepared dataframes keyed by split name.

    Returns:
        Curated examples followed by reproducibly sampled examples.
    """
    examples_cfg = config.get("baselines", {}).get("examples", {}).get("sst2", {})
    curated = [
        {"source": "curated", "text": text, "gold_label": None}
        for text in examples_cfg.get("curated", [])
    ]
    from_test = examples_cfg.get("from_test", {})
    split_name = str(from_test.get("split", "test"))
    sampled = sample_sst2_texts(
        splits[split_name],
        n=int(from_test.get("n", 0)),
        seed=int(from_test.get("seed", config.get("seed", 42))),
    )
    combined = curated + sampled
    logger.info("SST-2 explanation examples: %d curated + %d sampled", len(curated), len(sampled))
    return combined


def resolve_snli_examples(
    config: dict[str, Any],
    splits: dict[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    """Combine curated SNLI pairs with configured evaluation samples.

    Args:
        config: Project configuration containing baseline example settings.
        splits: Prepared dataframes keyed by split name.

    Returns:
        Curated examples followed by reproducibly sampled examples.
    """
    examples_cfg = config.get("baselines", {}).get("examples", {}).get("snli", {})
    curated_raw = examples_cfg.get("curated", [])
    curated: list[dict[str, Any]] = []
    for item in curated_raw:
        curated.append(
            {
                "source": "curated",
                "premise": str(item["premise"]),
                "hypothesis": str(item["hypothesis"]),
                "gold_label": item.get("gold_label"),
            }
        )
    from_test = examples_cfg.get("from_test", {})
    split_name = str(from_test.get("split", "test_explain"))
    sampled = sample_snli_pairs(
        splits[split_name],
        n=int(from_test.get("n", 0)),
        seed=int(from_test.get("seed", config.get("seed", 42))),
    )
    combined = curated + sampled
    logger.info("SNLI explanation examples: %d curated + %d sampled", len(curated), len(sampled))
    return combined
