"""Checks for text leakage between the primary evaluation splits."""

from itertools import combinations

import pandas as pd


def validate_split_separation(splits: dict[str, pd.DataFrame], *, columns: list[str]) -> None:
    """Reject identical inputs across train/val/test, ignoring derived subsets."""
    keys = {
        name: set(map(tuple, frame[columns].astype(str).to_numpy()))
        for name, frame in splits.items()
        if name in {"train", "val", "test"}
    }
    for left, right in combinations(keys, 2):
        overlap = keys[left] & keys[right]
        if overlap:
            raise ValueError(
                f"Text leakage between {left} and {right}: {len(overlap)} shared inputs. "
                "Regenerate data with scripts/prepare_data.py before training."
            )
