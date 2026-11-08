"""Reproducible random importance baseline for faithfulness sanity checks."""

from __future__ import annotations

import hashlib
import json
from time import perf_counter

import numpy as np

from common.interface import Explanation, PredictProbaModel, TextBatch, TokenAttribution
from explain.perturbation_context import prepare_context, validate_inputs


def explain_random(
    texts: TextBatch,
    *,
    model: PredictProbaModel | None = None,
    seed: int = 42,
    target: int | None = None,
    model_name: str = "none",
    task: str = "sst2",
) -> list[Explanation]:
    """Assign independent uniform scores using a local RNG keyed by seed and input.

    Args:
        texts: Sentences or NLI pairs.
        model: Optional model for original prediction, target and visible-word alignment.
        seed: Nonnegative random seed; experiments use 101/102/103.
        target: Class index, defaulting to each original prediction when a model is given.
        model_name: Identifier stored on the explanation.
        task: Dataset label stored on the explanation.

    Returns:
        One explanation per input. Scores are a random ranking, not class evidence.
        A given input/seed has the same scores regardless of batch order or size.

    Raises:
        ValueError: If input, seed, target or probability output is invalid.
    """
    validate_inputs(texts, target)
    if type(seed) is not int or seed < 0:
        raise ValueError("Random seed must be a nonnegative integer")
    results = []
    for item in texts:
        started = perf_counter()
        context = prepare_context(model, item, target)
        payload = json.dumps([seed, task, item], ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "big")))
        scores = rng.random(len(context.words))
        results.append(
            Explanation(
                [
                    TokenAttribution(w.text, float(value), w.segment, start=w.start, end=w.end)
                    for w, value in zip(context.words, scores, strict=True)
                ],
                "random",
                model_name,
                task,
                predicted_label=context.predicted,
                metadata={
                    "seed": seed,
                    "rng": "PCG64",
                    "distribution": "uniform_0_1",
                    "rng_key": "sha256(seed,task,input)",
                    "target_index": context.target,
                    "score": "random_ranking",
                    "model_run_id": getattr(model, "run_id", None),
                    "input_coverage": context.coverage,
                    "visible_source_ends": context.visible_ends,
                    "elapsed_seconds": perf_counter() - started,
                },
            )
        )
    return results
