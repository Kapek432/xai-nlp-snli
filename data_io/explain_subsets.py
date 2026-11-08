"""Publish immutable XAI cohorts independently of historical training splits."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from common.tasks import DatasetSpec, get_dataset
from data_io.polish import _sample
from data_io.prepared import load_prepared_splits
from data_io.validation import validate_split_separation


def _fingerprint(path: Path) -> dict[str, str | int]:
    payload = path.read_bytes()
    return {"sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)}


def _columns(spec: DatasetSpec) -> list[str]:
    return ["text"] if spec.task_type == "sentiment" else ["premise", "hypothesis"]


def _validate_frame(frame: pd.DataFrame, spec: DatasetSpec) -> None:
    required = [*_columns(spec), "label"]
    if frame.empty or not set(required) <= set(frame.columns):
        raise ValueError("Empty split or missing input/label columns")
    if not frame.label.isin(spec.label_names).all():
        raise ValueError("Invalid labels in prepared split")
    for column in _columns(spec):
        if (
            not frame[column]
            .map(lambda value: isinstance(value, str) and bool(value.strip()))
            .all()
        ):
            raise ValueError(f"Invalid text in {column}")


def _with_ids(test: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    test = test.copy().reset_index(drop=True)
    if "example_id" not in test:
        # Row position distinguishes repeated inputs; source hashes bind IDs to this version.
        ids = []
        for index, row in test.iterrows():
            payload = json.dumps(
                [*[row[column] for column in _columns(spec)], int(row.label)],
                ensure_ascii=False,
            ).encode("utf-8")
            digest = hashlib.sha256(payload).hexdigest()[:16]
            ids.append(f"{spec.id}:test:{index}:{digest}")
        test["example_id"] = ids
    _validate_ids(test)
    return test


def _validate_ids(frame: pd.DataFrame) -> None:
    if "example_id" not in frame or not frame.example_id.is_unique:
        raise ValueError("Example IDs must exist and be unique")
    if not frame.example_id.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("Example IDs must be nonempty strings")


def _preserved_subset(
    existing: pd.DataFrame, test: pd.DataFrame, spec: DatasetSpec, size: int
) -> pd.DataFrame:
    _validate_frame(existing, spec)
    if len(existing) != min(size, len(test)):
        raise ValueError("Existing test_explain size differs from the requested size")
    keys = [*_columns(spec), "label"]
    if test.duplicated(keys).any():
        raise ValueError("Cannot identify preserved examples uniquely in the test split")
    reference = test.set_index(keys).example_id.to_dict()
    records = list(existing[keys].itertuples(index=False, name=None))
    if any(record not in reference for record in records) or len(set(records)) != len(records):
        raise ValueError("Existing test_explain is not a unique subset of the test split")
    # Select canonical rows so existing IDs and source metadata cannot be changed by a subset.
    return (
        test.set_index("example_id", drop=False)
        .loc[[reference[record] for record in records]]
        .reset_index(drop=True)
    )


def prepare_explain_subsets(
    directory: Path,
    dataset_id: str,
    output: Path,
    *,
    full_size: int = 1000,
    slow_size: int = 250,
    seed: int = 42,
    preserve_existing: bool = False,
) -> Path:
    """Create a new version of nested cohorts without modifying source files.

    Args:
        directory: Prepared dataset containing primary Parquet splits and summary.json.
        dataset_id: Dataset from the shared catalog.
        output: New cohort version root; each dataset gets its own subdirectory.
        full_size: Maximum full-cohort size.
        slow_size: Maximum nested-cohort size, no greater than full_size.
        seed: Fixed sampling seed.
        preserve_existing: Retain the existing full cohort's examples and ordering.

    Returns:
        Published dataset directory containing two Parquet files and a manifest.

    Raises:
        ValueError: If source data, sizes, separation or source fingerprints are invalid.
        FileExistsError: If the destination already exists.
    """
    spec = get_dataset(dataset_id)
    destination = output / dataset_id
    if destination.exists():
        raise FileExistsError(f"Cohort already exists: {destination}")
    if full_size < 1 or slow_size < 1 or slow_size > full_size:
        raise ValueError("Cohort sizes must be positive and slow_size <= full_size")
    names = ["summary.json", "train.parquet", "val.parquet", "test.parquet"]
    if preserve_existing:
        names.append("test_explain.parquet")
    if spec.language == "pl":
        names = sorted({*names, *(p.name for p in directory.glob("*.parquet"))})
    source_files = {name: _fingerprint(directory / name) for name in names}
    if spec.language == "pl":
        splits, _ = load_prepared_splits(directory, dataset_id)
    else:
        splits = {
            name: pd.read_parquet(directory / f"{name}.parquet")
            for name in ["train", "val", "test"]
        }
    for name in ["train", "val", "test"]:
        _validate_frame(splits[name], spec)
    validate_split_separation(splits, columns=_columns(spec))
    test = _with_ids(splits["test"], spec)
    if preserve_existing:
        full = _preserved_subset(
            pd.read_parquet(directory / "test_explain.parquet"), test, spec, full_size
        )
    else:
        full = _sample(test, full_size, seed)
    slow = _sample(full, slow_size, seed)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "language": spec.language,
        "task_type": spec.task_type,
        "label_names": spec.label_names,
        "seed": seed,
        "selection": "preserved_test_explain" if preserve_existing else "stratified",
        "id_strategy": "source" if "example_id" in splits["test"] else "row_and_content_hash",
        "source_directory": str(directory.resolve()),
        "source_files": source_files,
        "source_revision": summary.get("source_revision"),
        "source": summary.get("source", spec.source),
        "duplicate_test_inputs": int(test.duplicated(_columns(spec)).sum()),
        "primary_input_overlap": {"train_test": 0, "val_test": 0, "train_val": 0},
        "requested_sizes": {"full": full_size, "slow": slow_size},
        "splits": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{dataset_id}-", dir=output) as staging:
        staged = Path(staging) / dataset_id
        staged.mkdir()
        for name, frame in [("test_explain", full), ("test_explain_slow", slow)]:
            path = staged / f"{name}.parquet"
            frame.to_parquet(path, index=False)
            manifest["splits"][name] = {
                **_fingerprint(path),
                "count": len(frame),
                "example_ids": frame.example_id.tolist(),
                "class_counts": {
                    str(label): int(count)
                    for label, count in frame.label.value_counts().sort_index().items()
                },
            }
        current = {name: _fingerprint(directory / name) for name in names}
        if current != source_files:
            raise ValueError("Source files changed during cohort preparation")
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if destination.exists():
            raise FileExistsError(f"Cohort already exists: {destination}")
        staged.rename(destination)
    return destination


def load_explain_subsets(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Read a published cohort, checking hashes, schema, IDs and nesting.

    Args:
        directory: Dataset cohort directory with manifest.json and two Parquet files.

    Returns:
        Full cohort, nested slow cohort and manifest, without requiring source files.

    Raises:
        ValueError: If the manifest or cohort files are inconsistent.
    """
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unknown XAI cohort schema version")
    spec = get_dataset(manifest["dataset_id"])
    if manifest.get("label_names") != {str(k): v for k, v in spec.label_names.items()}:
        raise ValueError("Cohort label schema mismatch")
    frames = []
    for name in ["test_explain", "test_explain_slow"]:
        path = directory / f"{name}.parquet"
        info = manifest["splits"][name]
        if _fingerprint(path)["sha256"] != info["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")
        frame = pd.read_parquet(path)
        _validate_frame(frame, spec)
        _validate_ids(frame)
        if len(frame) != info["count"] or frame.example_id.tolist() != info["example_ids"]:
            raise ValueError("Cohort count/ID mismatch")
        frames.append(frame)
    full, slow = frames
    canonical = full.set_index("example_id", drop=False)
    if not set(slow.example_id) <= set(full.example_id):
        raise ValueError("Slow cohort is not nested in the full cohort")
    if not slow.reset_index(drop=True).equals(
        canonical.loc[slow.example_id].reset_index(drop=True)
    ):
        raise ValueError("Slow cohort contents differ from the full cohort")
    return full, slow, manifest
