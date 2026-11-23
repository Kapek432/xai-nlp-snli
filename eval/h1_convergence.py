"""Convergence-controlled one-factor IG contrasts with stored intermediate words."""

from dataclasses import asdict

from eval.transformer_ig_audit import STEPS, assess_convergence
from explain.ig import explain_ig

CONDITIONS = {
    "reference": {},
    "baseline:zero": {"baseline": "zero"},
    "baseline:mean_training_embedding": {"baseline": "mean_training_embedding"},
    "aggregation:mean": {"aggregation": "mean"},
    "aggregation:max": {"aggregation": "max"},
    "score:probability": {"score": "probability"},
    "embedding_reduction:signed_max": {"embedding_reduction": "signed_max"},
}


def converged_explanation(model, item, *, target, options, steps=STEPS, batch_size=4):
    """Accept only consecutive accurate, word-stable levels for the fixed original target."""
    trace, previous = [], None
    accepted = False
    for n in steps:
        explanation = explain_ig(
            model,
            [item],
            target=target,
            n_steps=n,
            integration_method="gausslegendre",
            integration_batch_size=batch_size,
            **options,
        )[0]
        assessment = None
        if previous is not None:
            if previous.words() != explanation.words():
                raise ValueError("Word layout changed between quadrature levels")
            assessment = assess_convergence(
                previous.importances(),
                explanation.importances(),
                previous.metadata["convergence_delta"],
                explanation.metadata["convergence_delta"],
                previous.metadata["output_delta"],
                explanation.metadata["output_delta"],
                score=options.get("score", "logit"),
            )
            accepted = assessment["accepted"]
        trace.append(
            {
                "steps": n,
                "word_scores": explanation.importances(),
                "metadata": explanation.metadata,
                "assessment": assessment,
            }
        )
        if accepted:
            break
        previous = explanation
    return {"accepted": accepted, "trace": trace, "explanation": asdict(explanation)}


def paired_conditions(left, right):
    """Return sorted common accepted IDs; acceptance cannot depend on faithfulness."""
    return sorted(
        i for i in left.keys() & right.keys() if left[i]["accepted"] and right[i]["accepted"]
    )
