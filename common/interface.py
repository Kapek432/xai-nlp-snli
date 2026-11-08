"""Shared model and explanation interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

Segment = Literal["premise", "hypothesis", "text"]
TextInput = str | tuple[str, str]
TextBatch = list[str] | list[tuple[str, str]]


@dataclass(frozen=True)
class TokenAttribution:
    """Importance assigned to a single word (after optional subword aggregation)."""

    word: str
    importance: float
    segment: Segment | None = None
    kind: Literal["token", "feature"] = "token"
    # Half-open Unicode code-point offsets in the original segment (not bytes).
    start: int | None = None
    end: int | None = None


@dataclass
class Explanation:
    """Local explanation for one model prediction.

    Attributes:
        attributions: Word-level importance scores.
        method: Explanation method name (e.g. ``ig``, ``lime``).
        model_name: Identifier of the explained model.
        task: Task name (e.g. ``sst2``, ``snli``).
        predicted_label: Optional predicted class index or name.
        metadata: Extra method-specific fields (steps, seed, backend, ...).
    """

    attributions: list[TokenAttribution]
    method: str
    model_name: str
    task: str
    predicted_label: int | str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def words(self) -> list[str]:
        """Return words in attribution order."""
        return [item.word for item in self.attributions]

    def importances(self) -> list[float]:
        """Return importance scores in attribution order."""
        return [item.importance for item in self.attributions]


@runtime_checkable
class PredictProbaModel(Protocol):
    """Minimal model API used by explanation and evaluation code.

    For sentiment, ``texts`` is a list of strings.
    For NLI, ``texts`` is a list of ``(premise, hypothesis)`` pairs.
    """

    def predict_proba(self, texts: TextBatch) -> NDArray[np.floating]:
        """Return class probabilities for a batch of model inputs.

        Args:
            texts: Sentences or premise/hypothesis pairs.

        Returns:
            Probability array with shape (batch size, number of classes).
        """
        ...
