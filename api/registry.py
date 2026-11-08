"""Lazy, cached loading of trained models behind the shared ``predict_proba`` API."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from threading import Lock

from api.settings import ModelSpec
from common.interface import PredictProbaModel

logger = logging.getLogger(__name__)

Loader = Callable[[Path], PredictProbaModel]


class ModelUnavailableError(RuntimeError):
    """Raised when a model checkpoint is missing or its family has no loader yet."""


def _load_tfidf(path: Path) -> PredictProbaModel:
    from baselines.tfidf_lr import TfidfLogRegBaseline

    return TfidfLogRegBaseline.load(path)


def _load_bilstm(path: Path) -> PredictProbaModel:
    # Torch import is slow; only pay for it when a BiLSTM is requested.
    from neural.bilstm import BiLSTMPredictProba

    return BiLSTMPredictProba.load(path)


def _load_transformer(path: Path) -> PredictProbaModel:
    from neural.transformer import TransformerPredictProba

    return TransformerPredictProba.load(path)


DEFAULT_LOADERS: dict[str, Loader] = {
    "tfidf": _load_tfidf,
    "bilstm": _load_bilstm,
    "distilbert": _load_transformer,
    "herbert": _load_transformer,
}


class ModelRegistry:
    """Load each configured model once and keep it in memory."""

    def __init__(
        self, specs: dict[str, ModelSpec], loaders: dict[str, Loader] | None = None
    ) -> None:
        """Create a model registry with lazy checkpoint loading.

        Args:
            specs: Model specifications keyed by model ID.
            loaders: Optional family-to-loader mapping; defaults to project loaders.
        """
        self._specs = specs
        self._loaders = loaders if loaders is not None else DEFAULT_LOADERS
        self._cache: dict[str, PredictProbaModel] = {}
        self._signatures: dict[str, tuple[tuple[str, int, int, int], ...]] = {}
        self._lock = Lock()
        self._operation_locks = {model_id: Lock() for model_id in specs}

    def operation_lock(self, model_id: str):
        """Serialize calls that share a cached model and attribution hooks."""
        return self._operation_locks[model_id]

    def is_available(self, model_id: str) -> bool:
        """Check whether a model has a loader and an existing checkpoint.

        Args:
            model_id: Configured model identifier.

        Returns:
            True when the family is supported and its checkpoint path exists.
        """
        spec = self._specs[model_id]
        if spec.family not in self._loaders or spec.path is None or not spec.path.exists():
            return False
        if spec.family in {"distilbert", "herbert"}:
            required = ("xai_wrapper.json", "config.json", "tokenizer.json")
            return all((spec.path / name).is_file() for name in required) and any(
                (spec.path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
            )
        return True

    def get(self, model_id: str) -> PredictProbaModel:
        """Load or retrieve a model, refreshing a replaced checkpoint.

        Args:
            model_id: Configured model identifier.

        Returns:
            Model wrapper exposing predict_proba.

        Raises:
            KeyError: If the model is not configured.
            ModelUnavailableError: If no checkpoint or loader is available.
        """
        with self._lock:
            return self._get_current(model_id)

    def _get_current(self, model_id: str) -> PredictProbaModel:
        spec = self._specs[model_id]
        if not self.is_available(model_id):
            raise ModelUnavailableError(
                f"Model '{model_id}' is not available. Train it first: {spec.train_hint}"
            )
        assert spec.path is not None
        files = (
            sorted(p for p in spec.path.rglob("*") if p.is_file())
            if spec.path.is_dir()
            else [spec.path]
        )
        signature = tuple(
            (
                str(path.relative_to(spec.path)) if spec.path.is_dir() else path.name,
                stat.st_mtime_ns,
                stat.st_size,
                stat.st_ino,
            )
            for path in files
            for stat in [path.stat()]
        )
        if model_id in self._cache and self._signatures.get(model_id) == signature:
            return self._cache[model_id]
        logger.info("Loading model %s from %s", model_id, spec.path)
        try:
            model = self._loaders[spec.family](spec.path)
            if getattr(model, "dataset_id", spec.task) != spec.task:
                raise ValueError("Checkpoint belongs to a different dataset")
        except (OSError, ValueError, RuntimeError) as error:
            raise ModelUnavailableError(
                f"Nie można wczytać modelu '{model_id}'. Sprawdź kompletność checkpointu."
            ) from error
        self._cache[model_id] = model
        self._signatures[model_id] = signature
        return model
