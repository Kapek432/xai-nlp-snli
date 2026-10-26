"""Load Polish prepared splits only when their recorded bytes and schema match."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from common.tasks import get_dataset
from data_io.validation import validate_split_separation


def load_prepared_splits(
    directory: Path, dataset_id: str
) -> tuple[dict[str, pd.DataFrame], list[Path]]:
    """Load Polish splits after checking file hashes, schema and separation.

    Args:
        directory: Directory containing summary.json and prepared Parquet files.
        dataset_id: Expected dataset identifier.

    Returns:
        Loaded split dataframes and the list of files used as experiment inputs.

    Raises:
        ValueError: If hashes, metadata, labels, required splits or separation are invalid.
    """
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    inputs = [summary_path]
    splits = {}
    for name, info in summary.get("splits", {}).items():
        if name not in {"train", "val", "test", "test_explain", "test_explain_slow"}:
            raise ValueError(f"Unknown prepared split: {name}")
        path = directory / f"{name}.parquet"
        if hashlib.sha256(path.read_bytes()).hexdigest() != info.get("sha256"):
            raise ValueError(f"SHA-256 mismatch for {path}; regenerate prepared data")
        splits[name] = pd.read_parquet(path)
        inputs.append(path)
    spec = get_dataset(dataset_id)
    if summary.get("dataset_id") != dataset_id or summary.get("language") != "pl":
        raise ValueError("Prepared dataset metadata does not match requested Polish dataset")
    if summary.get("label_names") != {str(k): v for k, v in spec.label_names.items()}:
        raise ValueError("Prepared label schema does not match the dataset")
    if not {"train", "val", "test"} <= splits.keys():
        raise ValueError("Prepared data must contain train, val and test splits")
    for name, frame in splits.items():
        if frame.empty or not set(frame.label) <= set(spec.label_names):
            raise ValueError(f"Empty or invalid labels in split {name}")
    columns = ["text"] if spec.task_type == "sentiment" else ["premise", "hypothesis"]
    validate_split_separation(splits, columns=columns)
    return splits, inputs
