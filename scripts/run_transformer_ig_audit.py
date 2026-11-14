"""Resume per-example Transformer IG convergence controls without replacing publications."""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from common.config import PROJECT_ROOT
from common.interface import Explanation, TokenAttribution
from common.runs import _write_json, fingerprint_files
from eval.explanation_store import digest
from eval.faithfulness import evaluate_faithfulness
from eval.transformer_ig_audit import PROTOCOL, STEPS, assess_convergence, checked_record
from explain.ig import explain_ig
from scripts.evaluate_transformer_ig_ablations import K_VALUES, MODELS, REMOVALS, AblationModel
from scripts.package_transformer_ig_audit import INPUTS


def _runtime(device):
    return {
        "device": str(device),
        "python": platform.python_version(),
        "device_name": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "cuda": torch.version.cuda,
        "versions": {p: version(p) for p in ("torch", "captum", "transformers", "numpy")},
    }


def _one(model, item, old, *, score, steps, batch_size, binding, identifier):
    started = perf_counter()
    original = model.predict_proba([item])[0]
    target = old["target_index"]
    if (
        int(original.argmax()) != target
        or abs(float(original[target]) - old["original_target_probability"]) > 1e-4
    ):
        raise ValueError(f"Original probability differs from historical checkpoint: {identifier}")
    encoded = model.encode_for_attribution([item])
    actual, _ = model.attribution_embeddings(encoded)
    with torch.no_grad():
        embedded_prob = model.attribution_logits(actual, encoded).softmax(-1)[0]
    if not torch.allclose(embedded_prob.cpu(), torch.as_tensor(original), atol=1e-5, rtol=1e-5):
        raise ValueError("Native and embedding forward disagree")
    previous = None
    trace = []
    accepted = False
    for n in steps:
        explanation = explain_ig(
            model,
            [item],
            task=model.dataset_id,
            model_name=old.get("model_id", "transformer"),
            target=target,
            score=score,
            n_steps=n,
            integration_method="gausslegendre",
            integration_batch_size=batch_size,
        )[0]
        signature = [(a.word, a.segment, a.start, a.end) for a in explanation.attributions]
        historical = [(a["word"], a["segment"], a["start"], a["end"]) for a in old["attributions"]]
        if signature != historical:
            raise ValueError("Visible word projection differs from historical IG")
        assessment = None
        if previous is not None:
            assessment = assess_convergence(
                previous.importances(),
                explanation.importances(),
                previous.metadata["convergence_delta"],
                explanation.metadata["convergence_delta"],
                previous.metadata["output_delta"],
                explanation.metadata["output_delta"],
                score=score,
            )
            accepted = assessment["accepted"]
        trace.append({"steps": n, "metadata": explanation.metadata, "assessment": assessment})
        if accepted:
            break
        previous = explanation
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - started
    # All cases remain visible, including those that fail numerical acceptance.
    # Paired summaries decide which common IDs are eligible; no case is silently dropped.
    metrics = [
        row
        for removal in REMOVALS
        for row in evaluate_faithfulness(
            model,
            [item],
            [explanation],
            k_percents=list(K_VALUES),
            removal=removal,
        )
    ]
    old_explanation = Explanation(
        [TokenAttribution(**a) for a in old["attributions"]],
        "ig",
        "historical_ig",
        model.dataset_id,
        predicted_label=target,
        metadata={"target_index": target},
    )
    replay = [
        row
        for removal in REMOVALS
        for row in evaluate_faithfulness(
            model,
            [item],
            [old_explanation],
            k_percents=list(K_VALUES),
            removal=removal,
        )
    ]
    return {
        "binding": binding,
        "example_id": identifier,
        "target": target,
        "score": score,
        "accepted": accepted,
        "stop_reason": "accepted" if accepted else "step_budget",
        "trace": trace,
        "explanation": asdict(explanation),
        "metrics": metrics,
        "historical_replay": replay,
        "integration_elapsed_seconds": elapsed,
    }


def run(
    dataset: str,
    seed: int,
    *,
    device: str,
    output: Path,
    limit: int | None = None,
    max_steps: int = 2048,
    batch_size: int = 4,
    scores=("logit", "probability"),
) -> dict:
    """Run or resume checks with content-bound progress and exact runtime separation."""
    reference_path = PROJECT_ROOT / INPUTS / f"{dataset}.json"
    reference = json.loads(reference_path.read_text())
    run_ref = reference["runs"][str(seed)]
    cohort = PROJECT_ROOT / reference["cohort"]
    if (
        fingerprint_files([cohort / n for n in reference["cohort_files"]], cohort)
        != (reference["cohort_files"])
    ):
        raise ValueError("Frozen cohort changed")
    checkpoint = PROJECT_ROOT / run_ref["checkpoint"]
    if (
        fingerprint_files([checkpoint / n for n in run_ref["checkpoint_files"]], checkpoint)
        != (run_ref["checkpoint_files"])
    ):
        raise ValueError("Frozen checkpoint changed")
    steps = [n for n in STEPS if n <= max_steps]
    if len(steps) < 2 or max_steps not in STEPS:
        raise ValueError("Use a supported maximum with at least two quadrature levels")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; no silent CPU fallback")
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    source_files = [
        PROJECT_ROOT / p
        for p in (
            "scripts/run_transformer_ig_audit.py",
            "scripts/evaluate_transformer_ig_ablations.py",
            "eval/transformer_ig_audit.py",
            "eval/faithfulness.py",
            "explain/ig.py",
            "explain/perturbation_context.py",
            "common/words.py",
            "common/perturbations.py",
            "neural/transformer.py",
            "neural/transformer_encoding.py",
        )
    ]
    cases = pd.read_parquet(cohort / "test_explain_slow.parquet")
    if set(cases.example_id) != set(run_ref["examples"]):
        raise ValueError("Frozen historical reference does not match the complete cohort")
    if limit is not None:
        if limit < 1:
            raise ValueError("Pilot limit must be positive")
        cases = cases.head(limit)
    identity = {
        "dataset": dataset,
        "seed": seed,
        "protocol": PROTOCOL,
        "steps": steps,
        "scores": list(scores),
        "batch_size": batch_size,
        "runtime": _runtime(device),
        "reference_sha256": digest(reference),
        "limit": limit,
        "source_files": fingerprint_files(source_files, PROJECT_ROOT),
        "example_ids": cases.example_id.tolist(),
    }
    binding = digest(identity)
    directory = output / dataset / f"seed{seed}" / binding
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "identity.json", identity)
    model = None
    records = []
    for score in scores:
        for index, row in enumerate(cases.itertuples(index=False)):
            name = digest([row.example_id, score])
            path = directory / f"{name}.json"
            if path.exists():
                payload = checked_record(json.loads(path.read_text()), binding, row.example_id)
                if payload["score"] != score:
                    raise ValueError("Progress scale mismatch")
            else:
                if model is None:
                    model = AblationModel.load(checkpoint, device=device)
                item = (row.premise, row.hypothesis) if dataset in {"snli", "cdsc_e"} else row.text
                old = run_ref["examples"][row.example_id]
                if digest(item) != old["input_sha256"] or row.label != old["label"]:
                    raise ValueError("Case input differs from reference")
                payload = _one(
                    model,
                    item,
                    old,
                    score=score,
                    steps=steps,
                    batch_size=batch_size,
                    binding=binding,
                    identifier=row.example_id,
                )
                _write_json(path, {"payload": payload, "sha256": digest(payload)})
            records.append(
                {
                    "example_id": row.example_id,
                    "score": score,
                    "accepted": payload["accepted"],
                    "path": path.name,
                }
            )
            print(
                f"{dataset}/{seed}/{score} {index + 1}/{len(cases)} "
                f"accepted={payload['accepted']} steps={payload['trace'][-1]['steps']}",
                flush=True,
            )
    summary = {
        "binding": binding,
        "identity": identity,
        "complete": True,
        "full_protocol": limit is None
        and max_steps == STEPS[-1]
        and set(scores) == {"logit", "probability"},
        "records": records,
    }
    _write_json(directory / "completed.json", summary)
    return {
        "directory": str(directory),
        "complete": True,
        "full_protocol": summary["full_protocol"],
        "accepted": sum(r["accepted"] for r in records),
        "n": len(records),
    }


def main() -> None:
    """Execute one dataset/checkpoint; use the notebook for the complete matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "results/large/transformer_ig_audit"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    values = vars(args)
    values.pop("threads")
    print(json.dumps(run(**values), indent=2))


if __name__ == "__main__":
    main()
