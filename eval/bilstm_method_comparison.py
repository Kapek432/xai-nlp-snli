"""Fixed-target reference methods and descriptive paired contrasts for B validation."""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict
from time import perf_counter

from common.perturbations import top_k_indices
from eval.faithfulness import evaluate_faithfulness
from explain.grad_x_input import explain_grad_x_input
from explain.lime_expl import explain_lime
from explain.occlusion import explain_occlusion
from explain.random_baseline import explain_random
from explain.shap_expl import explain_shap
from neural.bilstm_ig_validation import digest

CONDITIONS = (
    {"id": "ig", "method": "ig", "seed": None},
    *({"id": f"random_{s}", "method": "random", "seed": s} for s in (101, 102, 103)),
    {"id": "occlusion_delete", "method": "occlusion", "mode": "delete", "seed": None},
    {"id": "occlusion_mask", "method": "occlusion", "mode": "mask", "seed": None},
    {"id": "grad_x_input", "method": "grad_x_input", "seed": None},
    *(
        {"id": f"lime_{s}", "method": "lime", "seed": s, "num_samples": 500}
        for s in (101, 102, 103)
    ),
    *({"id": f"shap_{s}", "method": "shap", "seed": s, "max_evals": 2049} for s in (101, 102, 103)),
)


def shared_context(context):
    """Keep input/model/target identity without assigning IG-specific units to other methods."""
    return {
        k: v
        for k, v in context.items()
        if k not in {"baseline", "score", "score_layout", "metric_scope"}
    }


def evaluate_reference(model, item, context, condition, settings):
    """Explain one fixed original class, then evaluate identical visible-word perturbations."""
    if (
        digest(list(item) if isinstance(item, tuple) else item) != context["input_digest"]
        or model.run_id != context["run_id"]
        or model.dataset_id != context["dataset"]
        or model.model.architecture != "b"
    ):
        raise ValueError("Reference input or checkpoint identity differs")
    started = perf_counter()
    options = {
        "target": context["target"],
        "model_name": context["variant"],
        "task": context["dataset"],
    }
    method = condition["method"]
    if method == "random":
        exp = explain_random([item], model=model, seed=condition["seed"], **options)[0]
    elif method == "occlusion":
        exp = explain_occlusion(
            model,
            [item],
            mode=condition["mode"],
            mask_token=settings["mask_token"],
            batch_size=settings["batch_size"],
            **options,
        )[0]
    elif method == "grad_x_input":
        exp = explain_grad_x_input(model, [item], score="logit", aggregation="sum", **options)[0]
    elif method == "lime":
        exp = explain_lime(
            model,
            [item],
            seed=condition["seed"],
            num_samples=condition["num_samples"],
            mode="delete",
            kernel_width=25.0,
            ridge_alpha=1.0,
            batch_size=settings["batch_size"],
            **options,
        )[0]
    elif method == "shap":
        exp = explain_shap(
            model,
            [item],
            seed=condition["seed"],
            max_evals=condition["max_evals"],
            mode="delete",
            batch_size=settings["batch_size"],
            **options,
        )[0]
    else:
        raise ValueError("Use immutable source records for IG; unknown reference method")
    explanation_seconds = perf_counter() - started
    if (
        exp.predicted_label != context["target"]
        or exp.metadata["target_index"] != context["target"]
    ):
        raise ValueError("Reference original target differs")
    exp.metadata["comparison_condition_id"] = condition["id"]
    rows, endpoints = [], []
    for removal in settings["removals"]:
        computed = evaluate_faithfulness(
            model,
            [item],
            [exp],
            k_percents=[0, *settings["k_percents"], 100],
            removal=removal,
            mask_token=settings["mask_token"] if removal == "mask" else None,
            ranking=settings["ranking"],
            batch_size=settings["batch_size"],
        )
        zero, full = computed[0], computed[-1]
        if (
            zero["comprehensiveness"] != 0
            or full["sufficiency"] != 0
            or not math.isclose(
                zero["sufficiency"], full["comprehensiveness"], rel_tol=0, abs_tol=1e-7
            )
        ):
            raise ValueError("Reference endpoint control failed")
        rows.extend(computed[1:-1])
        endpoints.append(
            {
                "removal": removal,
                "comp_at_zero": zero["comprehensiveness"],
                "suff_at_hundred": full["sufficiency"],
            }
        )
    return {
        "explanation": asdict(exp),
        "metric_rows": rows,
        "endpoint_controls": endpoints,
        "explanation_seconds": explanation_seconds,
        "total_seconds": perf_counter() - started,
    }


def validate_payload(payload, context, condition, settings):
    """Check metric grid, visible selections and target probability arithmetic on resume."""
    exp, rows = payload["explanation"], payload["metric_rows"]
    if (
        exp["method"] != condition["method"]
        or exp["task"] != context["dataset"]
        or exp["predicted_label"] != context["target"]
        or exp["metadata"]["target_index"] != context["target"]
        or exp["metadata"]["model_run_id"] != context["run_id"]
    ):
        raise ValueError("Saved method/target/run differs")
    expected_score = {
        "ig": "logit",
        "grad_x_input": "logit",
        "random": "random_ranking",
        "occlusion": "probability_drop",
        "lime": "local_probability_coefficient",
        "shap": "probability",
    }[condition["method"]]
    if exp["metadata"]["score"] != expected_score:
        raise ValueError("Saved method attribution units differ")
    if condition["method"] != "ig":
        if exp["metadata"]["comparison_condition_id"] != condition["id"]:
            raise ValueError("Saved reference condition differs")
        if condition["seed"] is not None and exp["metadata"]["seed"] != condition["seed"]:
            raise ValueError("Saved explanation seed differs")
        for parameter in ("num_samples", "max_evals", "mode"):
            if parameter in condition and exp["metadata"][parameter] != condition[parameter]:
                raise ValueError("Saved reference parameters differ")
    expected = {(r, k) for r in settings["removals"] for k in settings["k_percents"]}
    if len(rows) != len(expected) or {(r["removal"], r["k_percent"]) for r in rows} != expected:
        raise ValueError("Saved reference metric grid differs")
    scores = [a["importance"] for a in exp["attributions"]]
    for r in rows:
        if (
            r["target_index"] != context["target"]
            or r["model_run_id"] != context["run_id"]
            or r["ranking"] != settings["ranking"]
            or r["visible_n"] != len(scores)
            or r["selected_indices"]
            != top_k_indices(scores, r["k_percent"], ranking=settings["ranking"])
            or r["selected_n"] != len(r["selected_indices"])
            or r["mask_token"] != (settings["mask_token"] if r["removal"] == "mask" else None)
        ):
            raise ValueError("Saved reference selection or evaluation context differs")
        for metric, probability in (
            ("comprehensiveness", "removed_target_probability"),
            ("sufficiency", "retained_target_probability"),
        ):
            a, b, value = r["original_target_probability"], r[probability], r[metric]
            if (
                not all(math.isfinite(v) for v in (a, b, value))
                or not 0 <= a <= 1
                or not 0 <= b <= 1
                or not math.isclose(a - b, value, rel_tol=0, abs_tol=1e-12)
            ):
                raise ValueError("Saved reference probability drop differs")
    controls = payload["endpoint_controls"]
    if (
        len(controls) != 2
        or {c["removal"] for c in controls} != set(settings["removals"])
        or any(c["comp_at_zero"] != 0 or c["suff_at_hundred"] != 0 for c in controls)
    ):
        raise ValueError("Saved reference endpoint controls differ")


def paired_contrast(left, right, *, removal, k):
    """Compute descriptive IG-minus-reference differences only on checked common case IDs.

    Inputs map case IDs to complete records. No unmatched case, training seed or
    explanation seed is pooled. No confidence interval or population claim is made.
    """
    all_records = [*left.values(), *right.values()]
    models = {
        (
            r["context"]["run_id"],
            r["context"]["variant"],
            r["context"]["seed"],
            digest(r["context"]["checkpoint"]),
        )
        for r in all_records
    }
    if len(models) > 1:
        raise ValueError("Paired records mix model runs or training seeds")
    for group in (left, right):
        if len({digest(r["condition"]) for r in group.values()}) > 1:
            raise ValueError("Paired records mix reference conditions or explanation seeds")
    common = sorted(set(left) & set(right))
    differences = {m: [] for m in ("comprehensiveness", "sufficiency")}
    for case_id in common:
        a, b = left[case_id], right[case_id]
        if a["context"] != b["context"]:
            raise ValueError("Paired checkpoint/input/target context differs")
        ea, eb = (r["evaluation"]["explanation"] for r in (a, b))

        def spans(e):
            return [(w["word"], w["segment"], w["start"], w["end"]) for w in e["attributions"]]

        if spans(ea) != spans(eb):
            raise ValueError("Paired visible word offsets differ")
        ar, br = [
            next(
                q
                for q in r["evaluation"]["metric_rows"]
                if q["removal"] == removal and q["k_percent"] == k
            )
            for r in (a, b)
        ]
        if not math.isclose(
            ar["original_target_probability"],
            br["original_target_probability"],
            rel_tol=0,
            abs_tol=1e-6,
        ):
            raise ValueError("Paired original probabilities differ")
        for metric in differences:
            differences[metric].append(ar[metric] - br[metric])
    return {
        "left_available": len(left),
        "right_available": len(right),
        "n_common": len(common),
        "common_case_ids": common,
        "excluded_left_ids": sorted(set(left) - set(right)),
        "excluded_right_ids": sorted(set(right) - set(left)),
        **{
            f"mean_difference_{m}": statistics.mean(v) if v else None
            for m, v in differences.items()
        },
        "difference": "IG minus reference; positive comp and negative suff favor IG",
    }
