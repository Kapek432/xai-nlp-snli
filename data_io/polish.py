"""Validation, sampling and publication shared by the Polish adapters."""

from __future__ import annotations

import hashlib
import json
import random
import re
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from common.tasks import DatasetSpec
from data_io.sst2 import _save_splits
from data_io.validation import validate_split_separation


def validate_options(
    revision: str,
    explain_subset_size: int,
    slow_subset_size: int,
    processed_dir: Path | str | None,
    dataset_id: str,
) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("source revision must be a full 40-character Hub commit SHA")
    if explain_subset_size < 1 or slow_subset_size < 1:
        raise ValueError("Explanation sample sizes must be positive")
    if processed_dir is not None and (Path(processed_dir) / dataset_id).exists():
        raise FileExistsError(f"Dataset already exists: {Path(processed_dir) / dataset_id}")


def text_column(values: Any, *, name: str) -> list[str]:
    texts = list(values)
    if any(not isinstance(value, str) or not value.strip() for value in texts):
        raise ValueError(f"Invalid text in {name}: expected nonempty strings")
    return texts


def label_column(values: Any, mapping: dict[str, int]) -> list[int]:
    labels = list(values)
    if any(not isinstance(label, str) or label not in mapping for label in labels):
        raise ValueError("Unknown or missing source label; inspect the dataset revision")
    return [mapping[label] for label in labels]


def _sample(frame: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    """Proportional sampling with at least one row per observed class."""
    if size >= len(frame):
        return frame.copy().reset_index(drop=True)
    counts = frame.label.value_counts().sort_index().to_dict()
    if size < len(counts):
        raise ValueError("Explanation sample must include at least one example per class")
    allocation = dict.fromkeys(counts, 1)
    for _ in range(size - len(counts)):
        label = max(
            (label for label in counts if allocation[label] < counts[label]),
            key=lambda label: size * counts[label] / len(frame) - allocation[label],
        )
        allocation[label] += 1
    rng = random.Random(seed)
    selected = []
    for label in counts:
        selected.extend(rng.sample(frame.index[frame.label == label].tolist(), allocation[label]))
    rng.shuffle(selected)
    return frame.loc[selected].reset_index(drop=True)


def finish_splits(
    splits: dict[str, pd.DataFrame],
    *,
    spec: DatasetSpec,
    revision: str,
    source_columns: dict[str, str],
    seed: int,
    explain_subset_size: int,
    slow_subset_size: int,
    processed_dir: Path | str | None,
) -> dict[str, pd.DataFrame]:
    columns = ["text"] if spec.task_type == "sentiment" else ["premise", "hypothesis"]
    for name, frame in splits.items():
        if frame.empty:
            raise ValueError(f"Empty {spec.id} split: {name}")
    if set(splits["train"].label) != set(spec.label_names):
        raise ValueError("Training split must contain every class in the label schema")
    validate_split_separation(splits, columns=columns)
    splits["test_explain"] = _sample(splits["test"], explain_subset_size, seed)
    splits["test_explain_slow"] = _sample(splits["test_explain"], slow_subset_size, seed)
    if processed_dir is None:
        return splits
    root = Path(processed_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Publish only after every split and its metadata have been written successfully.
    with tempfile.TemporaryDirectory(prefix=f".{spec.id}-", dir=root) as staging:
        staged = Path(staging) / spec.id
        _save_splits(
            splits,
            staged,
            task=spec.id,
            seed=seed,
            extra_meta={
                "dataset_id": spec.id,
                "language": spec.language,
                "task_type": spec.task_type,
                "source": spec.source,
                "source_revision": revision,
                "source_columns": source_columns,
                "label_names": spec.label_names,
                "preprocessing_version": "polish_v1",
                "split_strategy": "official",
                "license_note": (
                    "Verify source distribution terms; PolEmo Hub metadata and card disagree"
                    if spec.id == "polemo2"
                    else "CC-BY-NC-SA-4.0 (dataset card)"
                ),
            },
        )
        summary_path = staged / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for name, info in summary["splits"].items():
            filename = f"{name}.parquet"
            info["path"] = filename
            info["sha256"] = hashlib.sha256((staged / filename).read_bytes()).hexdigest()
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        destination = root / spec.id
        if destination.exists():
            raise FileExistsError(f"Dataset already exists: {destination}")
        staged.rename(destination)
    return splits
