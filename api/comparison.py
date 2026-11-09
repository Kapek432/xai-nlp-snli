"""Compare real explanations for one model, input and fixed predicted class."""

from __future__ import annotations

import logging
from numbers import Integral
from time import perf_counter

from api.explainers import explain_interactive
from api.schemas import (
    AttributionOut,
    CompareIn,
    CompareOut,
    ComparisonMethodOut,
    ExplainOut,
    FaithfulnessPointOut,
    PredictIn,
    PredictOut,
)
from api.settings import ModelSpec
from common.interface import Explanation, PredictProbaModel, TextInput
from eval.faithfulness import evaluate_faithfulness
from neural.vocab import Vocab

logger = logging.getLogger(__name__)
_PUBLIC_PARAMETERS = {
    "backend",
    "n_steps",
    "baseline",
    "integration_method",
    "score",
    "aggregation",
    "word_projection",
    "seed",
    "num_samples",
    "kernel_width",
    "ridge_alpha",
    "max_evals",
    "mode",
    "batch_size",
    "class_dependent",
    "head_fusion",
    "residual",
    "source_token",
}


def explanation_response(
    spec: ModelSpec,
    model: PredictProbaModel,
    explanation: Explanation,
    *,
    target: int | None = None,
    method: str | None = None,
) -> ExplainOut:
    """Serialize provenance and method settings without replacing signed scores."""
    label = explanation.predicted_label
    if isinstance(label, Integral):
        label = spec.dataset.labels[int(label)]
    return ExplainOut(
        model_id=spec.id,
        run_id=getattr(model, "run_id", None),
        method=method or explanation.method,
        predicted_label=str(label),
        target_index=target if target is not None else explanation.metadata.get("target_index"),
        parameters={k: v for k, v in explanation.metadata.items() if k in _PUBLIC_PARAMETERS},
        input_coverage=explanation.metadata.get("input_coverage"),
        attributions=[
            AttributionOut(
                word=a.word,
                importance=float(a.importance),
                segment=a.segment,
                kind=a.kind,
                start=a.start,
                end=a.end,
            )
            for a in explanation.attributions
        ],
    )


def compare_model(
    model: PredictProbaModel,
    spec: ModelSpec,
    item: TextInput,
    body: CompareIn,
) -> CompareOut:
    """Compute complete explanations before optional word-faithfulness evaluation.

    The caller holds the registry's model-operation lock throughout this call.
    A failure of one method is reported without losing other completed methods.
    """
    probs = model.predict_proba([item])[0]
    target = int(probs.argmax())
    labels = list(spec.dataset.labels)
    prediction = PredictOut(
        model_id=spec.id,
        run_id=getattr(model, "run_id", None),
        task=spec.task,
        dataset_id=spec.task,
        task_type=spec.dataset.task_type,
        language=spec.dataset.language,
        labels=labels,
        probabilities=[float(p) for p in probs],
        predicted_index=target,
        predicted_label=labels[target],
        input_coverage=model.input_coverage([item])[0]
        if hasattr(model, "input_coverage")
        else None,
    )
    results = []
    for method in body.methods:
        row = ComparisonMethodOut(method=method)
        started = perf_counter()
        try:
            if method == "linear_weights":
                explanation = model.explain_linear(item, target=target, top_k=None)
            else:
                explanation = explain_interactive(model, item, method, target=target)
            row.explanation = explanation_response(
                spec,
                model,
                explanation,
                target=target,
                method=method,
            )
        except (ValueError, TypeError, RuntimeError, FloatingPointError) as error:
            logger.exception("Comparison explanation failed for %s", method)
            row.error = str(error)
        row.explanation_seconds = perf_counter() - started
        if row.explanation is not None and body.include_faithfulness:
            if method == "linear_weights":
                row.faithfulness_error = (
                    "Wagi cech TF-IDF nie są atrybucjami wystąpień słów; "
                    "comp/suff są tu niedostępne."
                )
            else:
                try:
                    records = evaluate_faithfulness(
                        model,
                        [item],
                        [explanation],
                        k_percents=[1, 5, 10, 20, 50],
                        removal=body.removal,
                        mask_token=Vocab.UNK if spec.family == "bilstm" else None,
                        ranking="signed",
                        batch_size=8,
                    )
                    row.faithfulness = [FaithfulnessPointOut(**record) for record in records]
                except (ValueError, TypeError, RuntimeError, FloatingPointError) as error:
                    logger.exception("Comparison faithfulness failed for %s", method)
                    row.faithfulness_error = str(error)
        results.append(row)
    return CompareOut(
        prediction=prediction,
        input=PredictIn(**body.model_dump()),
        include_faithfulness=body.include_faithfulness,
        removal=body.removal,
        methods=results,
    )
