"""Read only requested primary splits for leakage-safe transformer experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from common.tasks import get_dataset
from data_io.validation import validate_split_separation


def load_transformer_splits(
    directory: Path, dataset_id: str, names: tuple[str, ...] = ("train", "val")
) -> tuple[dict[str, pd.DataFrame], list[Path]]:
    """Validate selected split bytes and schema without opening unrequested test data.

    Args:
        directory: Existing prepared dataset directory.
        dataset_id: Canonical dataset identifier.
        names: Requested primary splits; tuning uses only train and val.

    Returns:
        Selected frames and exact input paths for run fingerprints.

    Raises:
        ValueError: If metadata, hashes, labels, text columns or separation are invalid.
    """
    if not names or not set(names) <= {"train", "val", "test"}:
        raise ValueError("Only primary dataset splits may be loaded")
    spec = get_dataset(dataset_id)
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("dataset_id", summary.get("task")) != dataset_id:
        raise ValueError("Prepared dataset identity mismatch")
    if spec.language == "pl" and (
        summary.get("language") != "pl"
        or summary.get("label_names") != {str(k): v for k, v in spec.label_names.items()}
    ):
        raise ValueError("Prepared Polish label schema mismatch")
    columns = ["text"] if spec.task_type == "sentiment" else ["premise", "hypothesis"]
    inputs, splits = [summary_path], {}
    for name in names:
        path = directory / f"{name}.parquet"
        info = summary.get("splits", {}).get(name, {})
        expected = info.get("sha256")
        if spec.language == "pl" and expected is None:
            raise ValueError("Prepared Polish split requires a recorded SHA-256")
        if expected is not None and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        frame = pd.read_parquet(path)
        if frame.empty or not {*columns, "label"} <= set(frame):
            raise ValueError(f"Empty or incomplete split: {name}")
        if not frame.label.isin(spec.label_names).all():
            raise ValueError(f"Invalid labels in {name}")
        for column in columns:
            if (
                not frame[column]
                .map(lambda value: isinstance(value, str) and bool(value.strip()))
                .all()
            ):
                raise ValueError(f"Invalid input text in {name}")
        splits[name] = frame
        inputs.append(path)
    validate_split_separation(splits, columns=columns)
    return splits, inputs
