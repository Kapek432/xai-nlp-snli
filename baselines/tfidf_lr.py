"""TF-IDF + logistic regression baselines for SST-2 and SNLI."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from common.interface import Explanation, TextBatch, TokenAttribution
from common.tasks import get_dataset

logger = logging.getLogger(__name__)

Mode = Literal["text", "pair", "hypothesis", "sst2", "snli_pair", "snli_hypothesis"]
LEGACY_MODES = {"sst2": "text", "snli_pair": "pair", "snli_hypothesis": "hypothesis"}


def _premise_docs(batch: list[str]) -> list[str]:
    """Extract premise side from ``premise <sep> hypothesis`` strings."""
    return [item.split(" <sep> ", 1)[0] for item in batch]


def _hypothesis_docs(batch: list[str]) -> list[str]:
    """Extract hypothesis side from ``premise <sep> hypothesis`` strings."""
    return [item.split(" <sep> ", 1)[1] for item in batch]


@dataclass
class Metrics:
    """Store classification scores for one evaluated split.

    Attributes:
        accuracy: Fraction of correctly classified examples.
        f1_macro: Unweighted mean of per-class F1 scores.
        f1_weighted: Mean of per-class F1 scores weighted by class support.
        n: Number of evaluated examples.
    """

    accuracy: float
    f1_macro: float
    f1_weighted: float
    n: int

    def as_dict(self) -> dict[str, float | int]:
        """Return metric values keyed by their report column names."""
        return {
            "accuracy": self.accuracy,
            "f1_macro": self.f1_macro,
            "f1_weighted": self.f1_weighted,
            "n": self.n,
        }


class TfidfLogRegBaseline:
    """Sklearn baseline exposing ``predict_proba`` for the shared project interface."""

    def __init__(
        self,
        *,
        mode: Mode,
        dataset_id: str | None = None,
        max_features: int = 50_000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
        C: float = 1.0,
        seed: int = 42,
    ) -> None:
        """Configure a TF-IDF and logistic regression model without fitting it.

        Args:
            mode: Text, pair or hypothesis input mode, including legacy EN aliases.
            dataset_id: Dataset identifier; required for generic input modes.
            max_features: Maximum vocabulary size per vectorizer.
            ngram_range: Inclusive minimum and maximum n-gram lengths.
            min_df: Minimum document frequency of a retained feature.
            C: Inverse regularization strength of logistic regression.
            seed: Random seed passed to the classifier.

        Raises:
            ValueError: If the input mode or dataset/task combination is unsupported.
        """
        self.mode = mode
        if mode not in {"text", "pair", "hypothesis", *LEGACY_MODES}:
            raise ValueError(f"Unknown input mode: {mode}")
        if dataset_id is None:
            if mode not in LEGACY_MODES:
                raise ValueError("Generic input modes require dataset_id")
            dataset_id = "sst2" if mode == "sst2" else "snli"
        self.dataset_id = dataset_id
        dataset = get_dataset(dataset_id)
        if (self.input_mode == "text") != (dataset.task_type == "sentiment"):
            raise ValueError(f"Input mode {mode} does not match {dataset.task_type}")
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.C = C
        self.seed = seed
        self.run_id: str | None = None
        self.pipeline: Pipeline | None = None
        self.label_names: dict[int, str] = {}

    @property
    def input_mode(self) -> str:
        """Return the canonical text, pair or hypothesis input mode."""
        return LEGACY_MODES.get(self.mode, self.mode)

    def fit(self, frame: pd.DataFrame, *, label_names: dict[int, str]) -> TfidfLogRegBaseline:
        """Fit the text representation and classifier on labeled training data.

        Args:
            frame: Training dataframe with text or premise/hypothesis columns and label.
            label_names: Mapping from numeric labels to dataset class names.

        Returns:
            This fitted model.

        Raises:
            ValueError: If generic-mode labels do not match the complete dataset schema.
        """
        if self.mode not in LEGACY_MODES:
            if label_names != get_dataset(self.dataset_id).label_names:
                raise ValueError("label names must match the dataset schema")
            if set(frame["label"]) != set(label_names):
                raise ValueError("Training labels must include every dataset label")
        self.label_names = label_names
        x = self._inputs_from_frame(frame)
        y = frame["label"].to_numpy()
        self.pipeline = self._build_pipeline()
        logger.info("Fitting %s on n=%d", self.mode, len(frame))
        self.pipeline.fit(x, y)
        return self

    def predict_proba(self, texts: TextBatch) -> NDArray[np.floating]:
        """Predict class probabilities for text inputs.

        Args:
            texts: Sentences or premise/hypothesis pairs matching the model input mode.

        Returns:
            Class probability array with one row per input.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted")
        return self.pipeline.predict_proba(self._normalize_batch(texts))

    def predict(self, texts: TextBatch) -> NDArray[np.int_]:
        """Predict class labels for text inputs.

        Args:
            texts: Sentences or premise/hypothesis pairs matching the model input mode.

        Returns:
            Predicted numeric class indices in input order.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted")
        return self.pipeline.predict(self._normalize_batch(texts))  # type: ignore

    def evaluate(self, frame: pd.DataFrame) -> Metrics:
        """Compute classification metrics on a labeled dataframe.

        Args:
            frame: Evaluation data matching the model input mode.

        Returns:
            Accuracy, macro-F1, weighted-F1 and example count.
        """
        texts = self._inputs_from_frame(frame)
        y_true = frame["label"].to_numpy()
        y_pred = self.pipeline.predict(texts)  # type: ignore[union-attr]
        return Metrics(
            accuracy=float(accuracy_score(y_true, y_pred)),
            f1_macro=float(f1_score(y_true, y_pred, average="macro")),
            f1_weighted=float(f1_score(y_true, y_pred, average="weighted")),
            n=int(len(frame)),
        )

    def explain_linear(
        self,
        text: str | tuple[str, str],
        *,
        target: int | None = None,
        top_k: int | None = None,
    ) -> Explanation:
        """Compute exact coefficient-times-TF-IDF contributions for one input.

        Contributions apply to class logits. Multiword n-grams remain whole features,
        not separate attributions for each word occurrence.

        Args:
            text: Sentence or premise/hypothesis pair to explain.
            target: Class index to explain; defaults to the predicted class.
            top_k: Maximum number of nonzero feature contributions, or all if None.

        Returns:
            Feature-level explanation sorted by absolute contribution.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted")

        batch = self._normalize_batch([text])  # type: ignore
        features = self.pipeline.named_steps["features"].transform(batch)
        classifier: LogisticRegression = self.pipeline.named_steps["clf"]
        if target is None:
            target = int(classifier.predict(features)[0])

        coef = classifier.coef_
        if coef.shape[0] == 1:
            # Binary LR stores a single positive-class row.
            weights = coef[0] if target == 1 else -coef[0]
        else:
            weights = coef[target]

        row = features.toarray()[0]
        scores = weights * row
        names = self._feature_names()
        pairs = [
            (name, float(score))
            for name, score, value in zip(names, scores, row, strict=True)
            if value != 0.0
        ]
        pairs.sort(key=lambda item: abs(item[1]), reverse=True)
        if top_k is not None:
            pairs = pairs[:top_k]

        segment: str | None
        if self.input_mode == "text":
            segment = "text"
        elif self.input_mode == "hypothesis":
            segment = "hypothesis"
        else:
            segment = None

        attributions: list[TokenAttribution] = []
        for name, score in pairs:
            item_segment = segment
            if self.input_mode == "pair":
                if name.startswith("premise__"):
                    item_segment = "premise"
                    name = name.removeprefix("premise__")
                elif name.startswith("hypothesis__"):
                    item_segment = "hypothesis"
                    name = name.removeprefix("hypothesis__")
            attributions.append(
                TokenAttribution(
                    word=name,
                    importance=score,
                    segment=item_segment,
                    kind="feature",
                )  # type: ignore[arg-type]
            )

        return Explanation(
            attributions=attributions,
            method="linear_weight_x_tfidf",
            model_name=f"tfidf_lr_{self.mode}",
            task=self.dataset_id,
            predicted_label=self.label_names.get(target, target),
            metadata={"target": target},
        )

    def class_weights(self, *, class_index: int) -> list[tuple[str, float]]:
        """Return every feature coefficient for one class logit.

        Args:
            class_index: Numeric class whose coefficients are requested.

        Returns:
            Feature-name and signed-coefficient pairs.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted")
        classifier: LogisticRegression = self.pipeline.named_steps["clf"]
        coef = classifier.coef_
        if coef.shape[0] == 1:
            weights = coef[0] if class_index == 1 else -coef[0]
        else:
            weights = coef[class_index]
        names = self._feature_names()
        return [(name, float(score)) for name, score in zip(names, weights.tolist(), strict=True)]

    def top_coefficients(self, *, class_index: int, top_k: int = 20) -> list[tuple[str, float]]:
        """Select class coefficients with the greatest absolute magnitude.

        Args:
            class_index: Numeric class whose coefficients are requested.
            top_k: Maximum number of features to return.

        Returns:
            Feature-name and signed-coefficient pairs ranked by absolute weight.
        """
        pairs = self.class_weights(class_index=class_index)
        pairs.sort(key=lambda item: abs(item[1]), reverse=True)
        return pairs[:top_k]

    def signed_top_coefficients(
        self,
        *,
        class_index: int,
        top_k: int = 15,
    ) -> dict[str, list[tuple[str, float]]]:
        """Select features supporting and opposing a class.

        Args:
            class_index: Numeric class whose coefficients are requested.
            top_k: Maximum number of features returned for each sign.

        Returns:
            Positive and negative lists of feature-name and coefficient pairs.
        """
        pairs = self.class_weights(class_index=class_index)
        positive = sorted(
            [(name, weight) for name, weight in pairs if weight > 0],
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]
        negative = sorted(
            [(name, weight) for name, weight in pairs if weight < 0],
            key=lambda item: item[1],
        )[:top_k]
        return {"positive": positive, "negative": negative}

    def save(self, path: Path | str) -> None:
        """Serialize the fitted model and its metadata.

        Args:
            path: Destination joblib file; parent directories are created as needed.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": self.mode,
            "dataset_id": self.dataset_id,
            "max_features": self.max_features,
            "ngram_range": self.ngram_range,
            "min_df": self.min_df,
            "C": self.C,
            "seed": self.seed,
            "run_id": self.run_id,
            "label_names": self.label_names,
            "pipeline": self.pipeline,
        }
        joblib.dump(payload, path)
        logger.info("Saved baseline to %s", path)

    @classmethod
    def load(cls, path: Path | str) -> TfidfLogRegBaseline:
        """Restore a saved model and its metadata.

        Args:
            path: Source joblib checkpoint.

        Returns:
            Restored TF-IDF and logistic regression wrapper.
        """
        payload = joblib.load(path)
        model = cls(
            mode=payload["mode"],
            dataset_id=payload.get("dataset_id"),
            max_features=payload["max_features"],
            ngram_range=tuple(payload["ngram_range"]),
            min_df=int(payload.get("min_df", 2)),
            C=payload["C"],
            seed=payload["seed"],
        )
        model.label_names = {int(key): value for key, value in payload["label_names"].items()}
        model.run_id = payload.get("run_id")
        model.pipeline = payload["pipeline"]
        return model

    def _build_pipeline(self) -> Pipeline:
        vectorizer_kwargs: dict[str, Any] = {
            "max_features": self.max_features,
            "ngram_range": self.ngram_range,
            "lowercase": True,
            "min_df": self.min_df,
        }
        if self.input_mode == "pair":
            from sklearn.preprocessing import FunctionTransformer

            features = FeatureUnion(
                [
                    (
                        "premise",
                        Pipeline(
                            [
                                ("select", FunctionTransformer(_premise_docs)),
                                ("tfidf", TfidfVectorizer(**vectorizer_kwargs)),
                            ]
                        ),
                    ),
                    (
                        "hypothesis",
                        Pipeline(
                            [
                                ("select", FunctionTransformer(_hypothesis_docs)),
                                ("tfidf", TfidfVectorizer(**vectorizer_kwargs)),
                            ]
                        ),
                    ),
                ]
            )
        else:
            features = TfidfVectorizer(**vectorizer_kwargs)

        clf = LogisticRegression(
            C=self.C,
            max_iter=2000,
            solver="lbfgs",
            random_state=self.seed,
            n_jobs=None if self.input_mode == "text" else None,
        )
        # Multi-class uses lbfgs fine; for large SNLI saga
        # can be faster but lbfgs is ok with subset.
        return Pipeline([("features", features), ("clf", clf)])

    def _feature_names(self) -> list[str]:
        assert self.pipeline is not None
        features = self.pipeline.named_steps["features"]
        if self.input_mode != "pair":
            return list(features.get_feature_names_out())

        names: list[str] = []
        for name, transformer in features.transformer_list:
            tfidf: TfidfVectorizer = transformer.named_steps["tfidf"]
            prefix = f"{name}__"
            names.extend(prefix + feature for feature in tfidf.get_feature_names_out())
        return names

    def _inputs_from_frame(self, frame: pd.DataFrame) -> list[str]:
        if self.input_mode == "text":
            return frame["text"].astype(str).tolist()
        if self.input_mode == "hypothesis":
            return frame["hypothesis"].astype(str).tolist()
        return [
            f"{premise} <sep> {hypothesis}"
            for premise, hypothesis in zip(
                frame["premise"].astype(str),
                frame["hypothesis"].astype(str),
                strict=True,
            )
        ]

    def _normalize_batch(self, texts: TextBatch) -> list[str]:
        if not texts:
            return []
        first = texts[0]
        if self.input_mode == "text" or self.input_mode == "hypothesis":
            if isinstance(first, tuple):
                if self.input_mode == "hypothesis":
                    return [hypothesis for _, hypothesis in texts]  # type: ignore[misc]
                return [premise for premise, _ in texts]  # type: ignore[misc]
            return list(texts)  # type: ignore[arg-type]
        # snli_pair
        if isinstance(first, tuple):
            return [f"{premise} <sep> {hypothesis}" for premise, hypothesis in texts]  # type: ignore[misc]
        return list(texts)  # type: ignore[arg-type]


def _params_from_mapping(params: dict[str, Any] | None) -> dict[str, Any]:
    if not params:
        return {}
    cleaned = dict(params)
    if "ngram_range" in cleaned:
        cleaned["ngram_range"] = tuple(cleaned["ngram_range"])
    return cleaned


def train_sst2(
    splits: dict[str, pd.DataFrame],
    *,
    seed: int = 42,
    params: dict[str, Any] | None = None,
) -> tuple[TfidfLogRegBaseline, dict[str, Metrics]]:
    """Fit an SST-2 sentiment baseline.

    Args:
        splits: Prepared SST-2 dataframes.
        seed: Classifier random seed.
        params: Optional TF-IDF and logistic regression settings.

    Returns:
        Fitted baseline and classification metrics for each prepared split.
    """
    from data_io.sst2 import LABEL_NAMES

    model = TfidfLogRegBaseline(mode="sst2", seed=seed, **_params_from_mapping(params))
    model.fit(splits["train"], label_names=LABEL_NAMES)
    metrics = {name: model.evaluate(frame) for name, frame in splits.items() if name != "train"}
    metrics["train"] = model.evaluate(splits["train"])
    return model, metrics


def train_snli(
    splits: dict[str, pd.DataFrame],
    *,
    seed: int = 42,
    params: dict[str, Any] | None = None,
) -> tuple[TfidfLogRegBaseline, dict[str, Metrics]]:
    """Fit an SNLI baseline using both premise and hypothesis.

    Args:
        splits: Prepared SNLI dataframes.
        seed: Classifier random seed.
        params: Optional TF-IDF and logistic regression settings.

    Returns:
        Fitted baseline and classification metrics for each prepared split.
    """
    from data_io.snli import LABEL_NAMES

    defaults = {"max_features": 30_000}
    defaults.update(_params_from_mapping(params))
    model = TfidfLogRegBaseline(mode="snli_pair", seed=seed, **defaults)  # type: ignore
    model.fit(splits["train"], label_names=LABEL_NAMES)
    metrics = {
        name: model.evaluate(frame)
        for name, frame in splits.items()
        if name in {"val", "test", "test_explain", "train"}
    }
    return model, metrics


def train_hypothesis_only(
    splits: dict[str, pd.DataFrame],
    *,
    seed: int = 42,
    params: dict[str, Any] | None = None,
) -> tuple[TfidfLogRegBaseline, dict[str, Metrics]]:
    """Fit an SNLI baseline using only the hypothesis.

    Args:
        splits: Prepared SNLI dataframes.
        seed: Classifier random seed.
        params: Optional TF-IDF and logistic regression settings.

    Returns:
        Fitted baseline and classification metrics for each prepared split.
    """
    from data_io.snli import LABEL_NAMES

    defaults = {"max_features": 30_000}
    defaults.update(_params_from_mapping(params))
    model = TfidfLogRegBaseline(mode="snli_hypothesis", seed=seed, **defaults)  # type: ignore
    model.fit(splits["train"], label_names=LABEL_NAMES)
    metrics = {
        name: model.evaluate(frame)
        for name, frame in splits.items()
        if name in {"val", "test", "test_explain", "train"}
    }
    return model, metrics


def write_metrics_csv(path: Path | str, rows: list[dict[str, Any]]) -> None:
    """Write metric rows to a CSV file.

    Args:
        path: Destination CSV file.
        rows: Metric records used as dataframe rows.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    logger.info("Wrote metrics to %s", path)


def write_json(path: Path | str, payload: dict[str, Any]) -> None:
    """Write a report as formatted JSON.

    Args:
        path: Destination JSON file.
        payload: JSON-serializable report data.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
