"""Hypothesis-artifact analysis for NLI explanations."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import fsum, isfinite

import numpy as np
from scipy.stats import spearmanr

from common.interface import Explanation, PredictProbaModel, TokenAttribution
from common.words import word_spans


def hypothesis_word_agreement(
    hypothesis: str,
    attributions: Iterable[TokenAttribution],
    coefficients: Mapping[str, float],
    *,
    top_k: int = 3,
) -> dict:
    """Compare absolute ranks on complete hypothesis unigrams shared by both models."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    complete = {(span.start, span.end, span.text) for span in word_spans(hypothesis)}
    scores: dict[str, float] = {}
    for token in attributions:
        word = token.word.lower()
        if (
            token.kind == "token"
            and token.segment == "hypothesis"
            and (token.start, token.end, token.word) in complete
            and re.fullmatch(r"\w{2,}", word)
            and word in coefficients
        ):
            scores[word] = max(scores.get(word, 0.0), abs(token.importance))
    words = sorted(scores)
    weights = {word: abs(coefficients[word]) for word in words}
    variable = len(set(scores.values())) > 1 and len(set(weights.values())) > 1
    overlap = None
    if len(words) > top_k and variable:
        xai_top = sorted(words, key=scores.__getitem__, reverse=True)[:top_k]
        linear_top = sorted(words, key=weights.__getitem__, reverse=True)[:top_k]
        overlap = len(set(xai_top).intersection(linear_top)) / top_k
    rho = None
    if len(words) >= 3 and variable:
        rho = float(spearmanr([scores[word] for word in words], list(weights.values())).statistic)
    return {"shared_words": len(words), "overlap": overlap, "spearman": rho}


def hypothesis_mass(explanation: Explanation) -> float | None:
    """Return the share of absolute word attribution on the hypothesis.

    Only token attributions in the premise and hypothesis count. Return None
    when there is no mass to divide, including for an empty explanation.
    """
    premise, hypothesis = [], []
    for token in explanation.attributions:
        if token.kind != "token" or token.segment not in {"premise", "hypothesis"}:
            continue
        if not isfinite(token.importance):
            raise ValueError("Word attribution must be finite")
        scores = premise if token.segment == "premise" else hypothesis
        scores.append(abs(token.importance))
    total = fsum(premise) + fsum(hypothesis)
    return fsum(hypothesis) / total if total else None


@dataclass(frozen=True)
class PremiseSwapResult:
    """Prediction and mean probability drop for one original NLI pair."""

    original_class: int
    original_probability: float
    delta_prem: float


def evaluate_premise_swaps(
    model: PredictProbaModel,
    premises: list[str],
    hypotheses: list[str],
    *,
    n_random_premises: int = 5,
    replacement_pool: list[str] | None = None,
    seed: int = 42,
    batch_size: int = 32,
) -> list[PremiseSwapResult]:
    """Measure the mean probability drop for each pair's original predicted class.

    Sample distinct alternative premises without replacement per example.
    Reusing the same pool, order and seed pairs the intervention across models.
    A negative drop means the replacement increased the original class score.
    """
    if len(premises) != len(hypotheses):
        raise ValueError("Premises and hypotheses must have the same length")
    if n_random_premises < 1 or batch_size < 1:
        raise ValueError("Replacement count and batch size must be positive")
    if not premises:
        return []

    pool = {}
    for text in premises if replacement_pool is None else replacement_pool:
        pool.setdefault(" ".join(text.split()).casefold(), text)
    candidates = list(pool.values())
    indices = {key: index for index, key in enumerate(pool)}
    excluded = [indices.get(" ".join(text.split()).casefold()) for text in premises]
    if len(candidates) - int(any(index is not None for index in excluded)) < n_random_premises:
        raise ValueError("Not enough distinct alternative premises")

    rng = np.random.default_rng(seed)
    results = []
    for start in range(0, len(premises), batch_size):
        original = list(
            zip(premises[start : start + batch_size], hypotheses[start : start + batch_size])
        )
        probabilities = model.predict_proba(original)
        rows = np.arange(len(original))
        targets = probabilities.argmax(axis=1)
        swapped = []
        for offset, (_, hypothesis) in enumerate(original):
            skip = excluded[start + offset]
            sampled = rng.choice(
                len(candidates) - int(skip is not None), n_random_premises, replace=False
            )
            if skip is not None:
                sampled += sampled >= skip
            swapped.extend((candidates[index], hypothesis) for index in sampled)
        changed = np.concatenate(
            [
                model.predict_proba(swapped[i : i + batch_size])
                for i in range(0, len(swapped), batch_size)
            ]
        )
        target_scores = changed[np.arange(len(swapped)), targets.repeat(n_random_premises)]
        original_scores = probabilities[rows, targets]
        drops = original_scores - target_scores.reshape(len(original), -1).mean(axis=1)
        results.extend(
            PremiseSwapResult(int(target), float(score), float(drop))
            for target, score, drop in zip(targets, original_scores, drops, strict=True)
        )
    return results


def premise_sensitivity(
    model: PredictProbaModel,
    premises: list[str],
    hypotheses: list[str],
    *,
    n_random_premises: int = 5,
) -> list[float]:
    """Return the mean probability drop for each original pair."""
    return [
        result.delta_prem
        for result in evaluate_premise_swaps(
            model, premises, hypotheses, n_random_premises=n_random_premises
        )
    ]
