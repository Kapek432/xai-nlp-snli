"""CDSC-E adapter: premise direction must be selected after a source audit."""

from pathlib import Path

import pandas as pd
from datasets import load_dataset

from common.tasks import get_dataset
from data_io.polish import finish_splits, label_column, text_column, validate_options

SPEC = get_dataset("cdsc_e")
LABEL_NAMES = SPEC.label_names
SOURCE_LABELS = {"ENTAILMENT": 0, "NEUTRAL": 1, "CONTRADICTION": 2}


def load_cdsc_e_splits(
    *,
    revision: str,
    premise_column: str | None,
    seed: int = 42,
    explain_subset_size: int = 200,
    slow_subset_size: int = 50,
    processed_dir: Path | str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load CDSC-E with an explicitly selected premise/hypothesis direction.

    Args:
        revision: Full 40-character commit SHA of the source dataset.
        premise_column: Source column to use as the premise: sentence_A or sentence_B.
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
    if premise_column not in {"sentence_A", "sentence_B"}:
        raise ValueError(
            "premise_column must explicitly select sentence_A or sentence_B after audit"
        )
    hypothesis_column = "sentence_B" if premise_column == "sentence_A" else "sentence_A"
    validate_options(revision, explain_subset_size, slow_subset_size, processed_dir, SPEC.id)
    dataset = load_dataset(SPEC.source, revision=revision)
    splits = {}
    for source_split, target_split in (("train", "train"), ("validation", "val"), ("test", "test")):
        source = dataset[source_split]
        premises = text_column(source[premise_column], name=f"{source_split}.{premise_column}")
        splits[target_split] = pd.DataFrame(
            {
                "example_id": [f"{SPEC.id}:{source_split}:{i}" for i in range(len(premises))],
                "source_pair_id": source["pair_ID"],
                "premise": premises,
                "hypothesis": text_column(source[hypothesis_column], name=hypothesis_column),
                "label": label_column(source["entailment_judgment"], SOURCE_LABELS),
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
        source_columns={
            premise_column: "premise",
            hypothesis_column: "hypothesis",
            "entailment_judgment": "label",
        },
    )
