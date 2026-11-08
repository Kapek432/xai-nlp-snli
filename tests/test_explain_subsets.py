"""Check immutable, nested XAI cohorts against their prepared source data."""

import hashlib
import json

import pandas as pd
import pytest

from data_io.explain_subsets import load_explain_subsets, prepare_explain_subsets


def make_source(tmp_path, dataset="sst2", *, existing=False):
    directory = tmp_path / "source" / dataset
    directory.mkdir(parents=True)
    splits = {}
    for name, size in [("train", 20), ("val", 8), ("test", 40)]:
        if dataset == "snli":
            frame = pd.DataFrame(
                {
                    "premise": [f"{name} premise {i}" for i in range(size)],
                    "hypothesis": [f"{name} hypothesis {i}" for i in range(size)],
                    "label": [i % 3 for i in range(size)],
                }
            )
        else:
            frame = pd.DataFrame(
                {
                    "text": [f"{name} text {i}" for i in range(size)],
                    "label": [i % 2 for i in range(size)],
                }
            )
        frame.to_parquet(directory / f"{name}.parquet", index=False)
        splits[name] = frame
    if existing:
        splits["test"].iloc[[7, 2, 9, 1, 5, 6]].to_parquet(
            directory / "test_explain.parquet", index=False
        )
    (directory / "summary.json").write_text(json.dumps({"task": dataset}))
    return directory


def fingerprints(directory):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}


def test_nested_stratified_samples_are_repeatable_and_do_not_modify_source(tmp_path):
    source = make_source(tmp_path)
    before = fingerprints(source)
    first = prepare_explain_subsets(source, "sst2", tmp_path / "first", full_size=16, slow_size=6)
    second = prepare_explain_subsets(source, "sst2", tmp_path / "second", full_size=16, slow_size=6)
    full, slow, manifest = load_explain_subsets(first)
    other, _, _ = load_explain_subsets(second)
    assert len(full) == 16 and len(slow) == 6
    assert full.example_id.is_unique
    assert set(slow.example_id) <= set(full.example_id)
    assert set(slow.label) == {0, 1}
    assert full.example_id.tolist() == other.example_id.tolist()
    assert manifest["splits"]["test_explain"]["class_counts"] == {"0": 8, "1": 8}
    assert fingerprints(source) == before
    assert manifest["source_files"]["test.parquet"]["sha256"] == before["test.parquet"]
    assert manifest["source_files"]["summary.json"]["sha256"] == before["summary.json"]


def test_existing_snli_cohort_is_retained_including_order(tmp_path):
    source = make_source(tmp_path, "snli", existing=True)
    result = prepare_explain_subsets(
        source, "snli", tmp_path / "output", full_size=6, slow_size=3, preserve_existing=True
    )
    full, slow, manifest = load_explain_subsets(result)
    expected = pd.read_parquet(source / "test_explain.parquet")
    assert full.premise.tolist() == expected.premise.tolist()
    assert set(slow.example_id) <= set(full.example_id)
    assert manifest["selection"] == "preserved_test_explain"
    assert "test_explain.parquet" in manifest["source_files"]


def test_small_test_is_used_whole_and_original_ids_survive(tmp_path):
    source = make_source(tmp_path)
    test = pd.read_parquet(source / "test.parquet")
    test["example_id"] = [f"original-{i}" for i in range(len(test))]
    test.loc[1, "text"] = test.loc[0, "text"]
    test.to_parquet(source / "test.parquet", index=False)
    result = prepare_explain_subsets(source, "sst2", tmp_path / "output", slow_size=6)
    full, _, manifest = load_explain_subsets(result)
    assert full.example_id.tolist() == test.example_id.tolist()
    assert manifest["duplicate_test_inputs"] == 1


def test_existing_destination_cannot_be_overwritten(tmp_path):
    source = make_source(tmp_path)
    result = prepare_explain_subsets(source, "sst2", tmp_path / "output", slow_size=6)
    before = fingerprints(result)
    with pytest.raises(FileExistsError):
        prepare_explain_subsets(source, "sst2", tmp_path / "output", slow_size=6)
    assert fingerprints(result) == before


def test_primary_split_leakage_is_rejected_before_publication(tmp_path):
    source = make_source(tmp_path)
    train = pd.read_parquet(source / "train.parquet")
    test = pd.read_parquet(source / "test.parquet")
    test.loc[0, "text"] = train.loc[0, "text"]
    test.to_parquet(source / "test.parquet", index=False)
    with pytest.raises(ValueError, match="leakage"):
        prepare_explain_subsets(source, "sst2", tmp_path / "output")
    assert not (tmp_path / "output" / "sst2").exists()


@pytest.mark.parametrize("kind", ["duplicate_id", "bad_label", "missing_id", "fractional_label"])
def test_invalid_test_data_is_rejected(tmp_path, kind):
    source = make_source(tmp_path)
    test = pd.read_parquet(source / "test.parquet")
    test["example_id"] = [f"id-{i}" for i in range(len(test))]
    if kind == "duplicate_id":
        test.loc[1, "example_id"] = test.loc[0, "example_id"]
    elif kind == "missing_id":
        test.loc[1, "example_id"] = None
    elif kind == "fractional_label":
        test["label"] = test.label.astype(float)
        test.loc[1, "label"] = 0.5
    else:
        test.loc[1, "label"] = 99
    test.to_parquet(source / "test.parquet", index=False)
    with pytest.raises(ValueError):
        prepare_explain_subsets(source, "sst2", tmp_path / "output")


def test_preserved_cohort_must_match_requested_size_and_test_contents(tmp_path):
    source = make_source(tmp_path, "snli", existing=True)
    with pytest.raises(ValueError, match="size"):
        prepare_explain_subsets(
            source, "snli", tmp_path / "one", full_size=7, slow_size=3, preserve_existing=True
        )
    subset = pd.read_parquet(source / "test_explain.parquet")
    subset.loc[0, "hypothesis"] = "not in the test set"
    subset.to_parquet(source / "test_explain.parquet", index=False)
    with pytest.raises(ValueError, match="test"):
        prepare_explain_subsets(
            source, "snli", tmp_path / "two", full_size=6, slow_size=3, preserve_existing=True
        )


def test_loader_rejects_modified_subset_bytes(tmp_path):
    source = make_source(tmp_path)
    result = prepare_explain_subsets(source, "sst2", tmp_path / "output", slow_size=6)
    with (result / "test_explain.parquet").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_explain_subsets(result)


def test_cli_prepares_only_requested_dataset(tmp_path):
    from scripts.prepare_explain_subsets import main

    source = make_source(tmp_path)
    main(
        [
            "--dataset",
            "sst2",
            "--source",
            str(source.parent),
            "--output",
            str(tmp_path / "cohorts"),
            "--full-size",
            "16",
            "--slow-size",
            "6",
        ]
    )
    full, slow, _ = load_explain_subsets(tmp_path / "cohorts" / "sst2")
    assert len(full) == 16 and len(slow) == 6
    assert not (tmp_path / "cohorts" / "snli").exists()


def test_cli_keeps_original_snli_cohort(tmp_path):
    from scripts.prepare_explain_subsets import main

    source = make_source(tmp_path, "snli", existing=True)
    main(
        [
            "--dataset",
            "snli",
            "--source",
            str(source.parent),
            "--output",
            str(tmp_path / "cohorts"),
            "--full-size",
            "6",
            "--slow-size",
            "3",
        ]
    )
    full, _, _ = load_explain_subsets(tmp_path / "cohorts" / "snli")
    assert (
        full.premise.tolist() == pd.read_parquet(source / "test_explain.parquet").premise.tolist()
    )
