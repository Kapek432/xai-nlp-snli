"""Resume historical H1 one-factor ablations under declared numerical acceptance."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from common.config import PROJECT_ROOT
from common.interface import Explanation, TokenAttribution
from common.runs import _write_json, fingerprint_files
from eval.explanation_store import digest
from eval.faithfulness import evaluate_faithfulness
from eval.h1_convergence import CONDITIONS, converged_explanation
from eval.transformer_ig_audit import PROTOCOL, STEPS, checked_record
from explain.ig import explain_ig
from scripts.evaluate_transformer_ig_ablations import K_VALUES, MODELS, AblationModel
from scripts.package_h1_convergence import INPUT_DIR
from scripts.run_transformer_ig_audit import _runtime


def run(dataset, output, device="cuda", limit=None, max_steps=2048):
    """Keep every outcome and bind resume to inputs, protocol, code and GPU runtime."""
    reference = json.loads((PROJECT_ROOT / INPUT_DIR / f"{dataset}.json").read_text())
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    if max_steps not in STEPS[1:]:
        raise ValueError("Unsupported quadrature limit")
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    checkpoint = PROJECT_ROOT / reference["checkpoint"]
    if (
        fingerprint_files([checkpoint / n for n in reference["checkpoint_files"]], checkpoint)
        != reference["checkpoint_files"]
    ):
        raise ValueError("Checkpoint changed")
    sources = [
        PROJECT_ROOT / p
        for p in [
            "scripts/run_h1_convergence.py",
            "eval/h1_convergence.py",
            "explain/ig.py",
            "eval/transformer_ig_audit.py",
            "eval/faithfulness.py",
            "scripts/evaluate_transformer_ig_ablations.py",
            "neural/transformer.py",
            "neural/transformer_encoding.py",
            "common/words.py",
            "common/perturbations.py",
            "explain/perturbation_context.py",
        ]
    ]
    identity = {
        "dataset": dataset,
        "reference_sha256": digest(reference),
        "runtime": _runtime(device),
        "protocol": PROTOCOL,
        "conditions": CONDITIONS,
        "max_steps": max_steps,
        "limit": limit,
        "sources": fingerprint_files(sources, PROJECT_ROOT),
    }
    binding = digest(identity)
    directory = output / dataset / binding
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "identity.json", identity)
    cases = reference["cases"][:limit] if limit else reference["cases"]
    model = None
    records = []
    for name, settings in CONDITIONS.items():
        for index, case in enumerate(cases, 1):
            key = digest([case["id"], name])
            path = directory / f"{key}.json"
            if path.exists():
                payload = checked_record(json.loads(path.read_text()), binding, case["id"])
                if payload["condition"] != name:
                    raise ValueError("Condition mismatch")
                status = "resumed"
            else:
                if model is None:
                    model = AblationModel.load(checkpoint, device=device)
                baseline = settings.get("baseline", "pad")
                model.reference_embedding = (
                    None
                    if baseline == "pad"
                    else torch.zeros_like(model.model.get_input_embeddings().weight[0])
                    if baseline == "zero"
                    else torch.tensor(
                        reference["mean_embedding"],
                        device=device,
                        dtype=model.model.get_input_embeddings().weight.dtype,
                    )
                )
                options = {k: v for k, v in settings.items() if k != "baseline"}
                options.update(task=dataset, model_name=MODELS[dataset])
                item = tuple(case["item"]) if isinstance(case["item"], list) else case["item"]
                if int(model.predict_proba([item]).argmax()) != case["target"]:
                    raise ValueError("Original target differs from historical H1")
                result = converged_explanation(
                    model,
                    item,
                    target=case["target"],
                    options=options,
                    steps=[n for n in STEPS if n <= max_steps],
                )
                result["explanation"]["metadata"]["baseline"] = baseline
                for level in result["trace"]:
                    level["metadata"]["baseline"] = baseline
                exp = result["explanation"]
                explanation = Explanation(
                    [TokenAttribution(**a) for a in exp["attributions"]],
                    exp["method"],
                    exp["model_name"],
                    exp["task"],
                    exp["predicted_label"],
                    exp["metadata"],
                )
                metrics = [
                    r
                    for removal in ("delete", "mask")
                    for r in evaluate_faithfulness(
                        model, [item], [explanation], k_percents=list(K_VALUES), removal=removal
                    )
                ]
                fixed = explain_ig(
                    model,
                    [item],
                    target=case["target"],
                    n_steps=50,
                    integration_batch_size=4,
                    **options,
                )[0]
                fixed.metadata["baseline"] = baseline
                replay = [
                    r
                    for removal in ("delete", "mask")
                    for r in evaluate_faithfulness(
                        model, [item], [fixed], k_percents=list(K_VALUES), removal=removal
                    )
                ]
                payload = {
                    "binding": binding,
                    "example_id": case["id"],
                    "label": case["label"],
                    "condition": name,
                    "settings": settings,
                    **result,
                    "metrics": metrics,
                    "fixed50_explanation": asdict(fixed),
                    "fixed50_metrics": replay,
                }
                _write_json(path, {"payload": payload, "sha256": digest(payload)})
                status = "computed"
            records.append({"example_id": case["id"], "condition": name, "file": path.name})
            print(
                f"{dataset}/{name} {index}/{len(cases)} {status} accepted={payload['accepted']}",
                flush=True,
            )
    complete = {
        "identity": identity,
        "binding": binding,
        "records": records,
        "complete": True,
        "full_protocol": limit is None and max_steps == 2048,
    }
    _write_json(directory / "completed.json", complete)
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-steps", type=int, default=2048)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(run(**vars(args)))
