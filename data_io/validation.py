"""Checks for text leakage between the primary evaluation splits."""

from itertools import combinations

import pandas as pd


def validate_split_separation(splits: dict[str, pd.DataFrame], *, columns: list[str]) -> None:
    """Reject identical inputs shared by primary evaluation splits.

    Args:
        splits: Dataframes keyed by split name; derived subsets are ignored.
        columns: Input columns defining one text or premise/hypothesis pair.

    Raises:
        ValueError: If train, val or test share identical input rows.
    """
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
