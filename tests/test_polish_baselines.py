"""Train actual small classifiers through dataset-neutral modes and run publication."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from baselines.tfidf_lr import TfidfLogRegBaseline
from common.config import load_config


def sentiment_frame(split="train"):
    return pd.DataFrame(
        {
            "text": [
                f"{split} {i} "
                + ["fatalny lekarz", "świetny hotel", "opis wizyty", "plusy minusy"][i % 4]
                for i in range(16)
            ],
            "label": [i % 4 for i in range(16)],
        }
    )


def test_polish_text_mode_roundtrip_and_explanation(tmp_path):
    model = TfidfLogRegBaseline(mode="text", dataset_id="polemo2", min_df=1)
    model.fit(
        sentiment_frame(), label_names={0: "negative", 1: "positive", 2: "neutral", 3: "ambiguous"}
    )
    expected = model.predict_proba(["świetny hotel"])
    assert expected.shape == (1, 4)
    explanation = model.explain_linear("świetny hotel")
    assert explanation.task == "polemo2"
    assert all(a.segment == "text" for a in explanation.attributions)
    model.save(tmp_path / "model.joblib")
    loaded = TfidfLogRegBaseline.load(tmp_path / "model.joblib")
    assert loaded.dataset_id == "polemo2"
    np.testing.assert_allclose(loaded.predict_proba(["świetny hotel"]), expected)


@pytest.mark.parametrize("mode", ["pair", "hypothesis"])
def test_polish_pair_modes_keep_segments_and_ignore_premise_only_when_expected(mode):
    frame = pd.DataFrame(
        {
            "premise": ["pies biegnie", "kot śpi", "człowiek czyta"] * 3,
            "hypothesis": ["zwierzę biegnie", "ktoś odpoczywa", "nikt nie czyta"] * 3,
            "label": [0, 1, 2] * 3,
        }
    )
    model = TfidfLogRegBaseline(mode=mode, dataset_id="cdsc_e", min_df=1)
    model.fit(frame, label_names={0: "entailment", 1: "neutral", 2: "contradiction"})
    explanation = model.explain_linear(("pies biegnie", "zwierzę biegnie"))
    assert explanation.task == "cdsc_e"
    segments = {a.segment for a in explanation.attributions}
    assert segments == ({"hypothesis"} if mode == "hypothesis" else {"premise", "hypothesis"})
    if mode == "hypothesis":
        np.testing.assert_allclose(
            model.predict_proba([("pies biegnie", "zwierzę biegnie")]),
            model.predict_proba([("inna przesłanka", "zwierzę biegnie")]),
        )


def test_generic_modes_reject_wrong_task_and_incomplete_label_schema():
    with pytest.raises(ValueError, match="sentiment"):
        TfidfLogRegBaseline(mode="pair", dataset_id="polemo2")
    model = TfidfLogRegBaseline(mode="text", dataset_id="polemo2", min_df=1)
    with pytest.raises(ValueError, match="label"):
        model.fit(
            sentiment_frame().query("label < 3"),
            label_names={
                0: "negative",
                1: "positive",
                2: "neutral",
                3: "ambiguous",
            },
        )


def test_polish_training_publishes_separate_results_and_preserves_en(tmp_path):
    from unittest.mock import patch

    from baselines.polish_training import train_polish_baselines
    from data_io.polemo2 import load_polemo2_splits

    config = load_config()
    config["paths"] = {key: str(tmp_path / key) for key in config["paths"]}
    config["baselines"]["defaults"]["polemo2"] = {"min_df": 1, "max_features": 50}
    processed = Path(config["paths"]["data_processed"])
    source_labels = [
        "__label__meta_minus_m",
        "__label__meta_plus_m",
        "__label__meta_zero",
        "__label__meta_amb",
    ]
    dataset = {
        split: {"sentence": sentiment_frame(split).text.tolist(), "target": source_labels * 4}
        for split in ("train", "validation", "test")
    }
    with patch("data_io.polemo2.load_dataset", return_value=dataset):
        load_polemo2_splits(revision="a" * 40, processed_dir=processed)
    results = Path(config["paths"]["results"])
    results.mkdir()
    (results / "baseline_metrics.csv").write_text("existing English result\n")
    run_id = train_polish_baselines(config, "polemo2")
    assert (results / "baseline_metrics.csv").read_text() == "existing English result\n"
    rows = pd.read_csv(results / "polemo2_baseline_metrics.csv")
    assert set(rows.dataset_id) == {"polemo2"}
    assert set(rows.run_id) == {run_id}
    assert set(rows.family) == {"tfidf", "majority"}
    report = json.loads((results / "polemo2_baseline_report.json").read_text())
    assert len(report["models"]["tfidf_polemo2"]["test"]["confusion_matrix"]) == 4
    manifest = json.loads((results / "runs" / run_id / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert any("summary.json" in name for name in manifest["inputs"])
    model = TfidfLogRegBaseline.load(
        Path(config["paths"]["models"]) / "baselines/polemo2_tfidf_lr.joblib"
    )
    assert model.run_id == run_id
    assert model.dataset_id == "polemo2"


def test_training_rejects_modified_prepared_data_before_creating_run(tmp_path):
    from baselines.polish_training import train_polish_baselines

    config = load_config()
    config["paths"] = {key: str(tmp_path / key) for key in config["paths"]}
    directory = Path(config["paths"]["data_processed"]) / "polemo2"
    directory.mkdir(parents=True)
    sentiment_frame().to_parquet(directory / "train.parquet")
    (directory / "summary.json").write_text(
        json.dumps(
            {
                "dataset_id": "polemo2",
                "splits": {"train": {"sha256": "wrong"}},
            }
        )
    )
    with pytest.raises(ValueError, match="hash|fingerprint|SHA"):
        train_polish_baselines(config, "polemo2")
    assert not (Path(config["paths"]["results"]) / "runs").exists()
