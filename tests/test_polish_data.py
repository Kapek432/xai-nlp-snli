"""Polish dataset boundary checks with local, synthetic Hub responses."""

import hashlib
import json

import pandas as pd
import pytest

from common import tasks
from data_io import cdsc_e, polemo2

REVISION = "a" * 40


def polemo_fixture():
    labels = [
        "__label__meta_minus_m",
        "__label__meta_plus_m",
        "__label__meta_zero",
        "__label__meta_amb",
    ]
    return {
        split: {
            "sentence": [f"{split} polska opinia {i} ąęł" for i in range(12)],
            "target": labels * 3,
        }
        for split in ("train", "validation", "test")
    }


def test_catalog_separates_language_task_and_dataset():
    assert tasks.get_dataset("sst2").task_type == "sentiment"
    assert tasks.get_dataset("polemo2").language == "pl"
    assert tasks.get_dataset("polemo2").label_names == {
        0: "negative",
        1: "positive",
        2: "neutral",
        3: "ambiguous",
    }
    assert tasks.get_dataset("cdsc_e").task_type == "nli"
    assert tasks.get_dataset("snli").has_rationales
    assert not tasks.get_dataset("cdsc_e").has_rationales
    with pytest.raises(ValueError, match="Unknown dataset"):
        tasks.get_dataset("new_unknown_dataset")


def test_polemo_keeps_four_classes_unicode_and_official_splits(monkeypatch, tmp_path):
    monkeypatch.setattr(polemo2, "load_dataset", lambda *a, **k: polemo_fixture())
    splits = polemo2.load_polemo2_splits(
        revision=REVISION,
        explain_subset_size=8,
        slow_subset_size=4,
        processed_dir=tmp_path,
    )
    assert splits["train"].label.tolist()[:4] == [0, 1, 2, 3]
    assert splits["test"].text.iloc[0] == "test polska opinia 0 ąęł"
    assert splits["test"].example_id.iloc[0] == "polemo2:test:0"
    assert len(splits["val"]) == 12
    assert len(splits["test_explain"]) == 8
    assert set(splits["test_explain_slow"].example_id) <= set(splits["test_explain"].example_id)
    assert set(splits["test_explain_slow"].label) == {0, 1, 2, 3}
    summary = json.loads((tmp_path / "polemo2" / "summary.json").read_text())
    assert summary["language"] == "pl"
    assert summary["source_revision"] == REVISION
    assert (
        summary["splits"]["test"]["sha256"]
        == hashlib.sha256((tmp_path / "polemo2" / "test.parquet").read_bytes()).hexdigest()
    )
    assert "sentence" in summary["source_columns"]
    assert (tmp_path / "polemo2" / "test.parquet").exists()
    with pytest.raises(FileExistsError):
        polemo2.load_polemo2_splits(revision=REVISION, processed_dir=tmp_path)


def test_explanation_samples_are_reproducible_and_allow_the_whole_test(monkeypatch):
    monkeypatch.setattr(polemo2, "load_dataset", lambda *a, **k: polemo_fixture())
    first = polemo2.load_polemo2_splits(revision=REVISION, explain_subset_size=99)
    second = polemo2.load_polemo2_splits(revision=REVISION, explain_subset_size=99)
    assert len(first["test_explain"]) == len(first["test"]) == 12
    for key in first:
        pd.testing.assert_frame_equal(first[key], second[key])


@pytest.mark.parametrize("bad_value", ["__label__unknown", None, 2])
def test_polemo_rejects_unknown_labels(monkeypatch, bad_value):
    dataset = polemo_fixture()
    dataset["train"]["target"][0] = bad_value
    monkeypatch.setattr(polemo2, "load_dataset", lambda *a, **k: dataset)
    with pytest.raises(ValueError, match="label"):
        polemo2.load_polemo2_splits(revision=REVISION)


@pytest.mark.parametrize("bad_text", [None, " ", 123])
def test_polemo_rejects_empty_or_nontext_inputs(monkeypatch, bad_text):
    dataset = polemo_fixture()
    dataset["test"]["sentence"][0] = bad_text
    monkeypatch.setattr(polemo2, "load_dataset", lambda *a, **k: dataset)
    with pytest.raises(ValueError, match="text"):
        polemo2.load_polemo2_splits(revision=REVISION)


def test_leakage_does_not_publish_partial_dataset(monkeypatch, tmp_path):
    dataset = polemo_fixture()
    dataset["test"]["sentence"][0] = dataset["train"]["sentence"][0]
    monkeypatch.setattr(polemo2, "load_dataset", lambda *a, **k: dataset)
    with pytest.raises(ValueError, match="leakage"):
        polemo2.load_polemo2_splits(revision=REVISION, processed_dir=tmp_path)
    assert not (tmp_path / "polemo2").exists()


def test_revision_and_sample_sizes_are_validated_before_loading(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("Invalid options must be rejected before contacting Hub")

    monkeypatch.setattr(polemo2, "load_dataset", no_network)
    with pytest.raises(ValueError, match="revision"):
        polemo2.load_polemo2_splits(revision="main")
    with pytest.raises(ValueError, match="positive"):
        polemo2.load_polemo2_splits(revision=REVISION, explain_subset_size=0)


def test_cdsc_requires_explicit_direction_and_maps_labels(monkeypatch):
    dataset = {
        split: {
            "pair_ID": list(range(6)),
            "sentence_A": [f"{split} hipoteza {i}" for i in range(6)],
            "sentence_B": [f"{split} przesłanka {i}" for i in range(6)],
            "entailment_judgment": ["ENTAILMENT", "NEUTRAL", "CONTRADICTION"] * 2,
        }
        for split in ("train", "validation", "test")
    }
    monkeypatch.setattr(cdsc_e, "load_dataset", lambda *a, **k: dataset)
    with pytest.raises(ValueError, match="premise_column"):
        cdsc_e.load_cdsc_e_splits(revision=REVISION, premise_column=None)
    splits = cdsc_e.load_cdsc_e_splits(revision=REVISION, premise_column="sentence_B")
    assert splits["train"].premise.iloc[0] == "train przesłanka 0"
    assert splits["train"].hypothesis.iloc[0] == "train hipoteza 0"
    assert splits["train"].label.tolist() == [0, 1, 2, 0, 1, 2]
    assert len(splits["test_explain"]) == 6


def test_undersized_explanation_sample_is_rejected(monkeypatch):
    monkeypatch.setattr(polemo2, "load_dataset", lambda *a, **k: polemo_fixture())
    with pytest.raises(ValueError, match="class"):
        polemo2.load_polemo2_splits(revision=REVISION, explain_subset_size=3)


def test_rare_classes_survive_a_small_explanation_sample(monkeypatch):
    dataset = polemo_fixture()
    dataset["test"] = {
        "sentence": [f"test polska opinia {i}" for i in range(100)],
        "target": ["__label__meta_minus_m"] * 97
        + [
            "__label__meta_plus_m",
            "__label__meta_zero",
            "__label__meta_amb",
        ],
    }
    monkeypatch.setattr(polemo2, "load_dataset", lambda *a, **k: dataset)
    splits = polemo2.load_polemo2_splits(revision=REVISION, explain_subset_size=4)
    assert sorted(splits["test_explain"].label) == [0, 1, 2, 3]


def test_failed_write_does_not_publish_partial_data(monkeypatch, tmp_path):
    monkeypatch.setattr(polemo2, "load_dataset", lambda *a, **k: polemo_fixture())
    original = pd.DataFrame.to_parquet
    writes = 0

    def fail_second_write(frame, *args, **kwargs):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("disk full")
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_second_write)
    with pytest.raises(OSError, match="disk full"):
        polemo2.load_polemo2_splits(revision=REVISION, processed_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []
