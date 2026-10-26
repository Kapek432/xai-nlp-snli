"""PolEmo2.0-IN: four-class review sentiment, with original split boundaries."""

from pathlib import Path

import pandas as pd
from datasets import load_dataset

from common.tasks import get_dataset
from data_io.polish import finish_splits, label_column, text_column, validate_options

SPEC = get_dataset("polemo2")
LABEL_NAMES = SPEC.label_names
SOURCE_LABELS = {
    "__label__meta_minus_m": 0,
    "__label__meta_plus_m": 1,
    "__label__meta_zero": 2,
    "__label__meta_amb": 3,
}


def load_polemo2_splits(
    *,
    revision: str,
    seed: int = 42,
    explain_subset_size: int = 200,
    slow_subset_size: int = 50,
    processed_dir: Path | str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load four-class PolEmo2.0-IN while preserving official split boundaries.

    Args:
        revision: Full 40-character commit SHA of the source dataset.
        seed: Seed for reproducible explanation subsets.
        explain_subset_size: Maximum number of test examples in the explanation subset.
        slow_subset_size: Maximum size of the nested subset for slower explanation methods.
        processed_dir: Optional base directory in which to publish prepared data.

    Returns:
        Training, validation, test and nested explanation dataframes.

    Raises:
        ValueError: If options, source texts, labels or split separation are invalid.
        FileExistsError: If the output dataset directory already exists.
    """
    validate_options(revision, explain_subset_size, slow_subset_size, processed_dir, SPEC.id)
    dataset = load_dataset(SPEC.source, revision=revision)
    splits = {}
    for source_split, target_split in (("train", "train"), ("validation", "val"), ("test", "test")):
        source = dataset[source_split]
        texts = text_column(source["sentence"], name=f"{source_split}.sentence")
        splits[target_split] = pd.DataFrame(
            {
                "example_id": [f"{SPEC.id}:{source_split}:{i}" for i in range(len(texts))],
                "text": texts,
                "label": label_column(source["target"], SOURCE_LABELS),
            }
        )
    return finish_splits(
        splits,
        spec=SPEC,
        revision=revision,
        seed=seed,
        explain_subset_size=explain_subset_size,
        slow_subset_size=slow_subset_size,
        processed_dir=processed_dir,
        source_columns={"sentence": "text", "target": "label"},
    )
