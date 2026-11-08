"""Summarize verified final replicas and smoke-check seed42 prediction/IG on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from common.tasks import get_dataset
from explain.ig import explain_ig
from neural.bilstm import BiLSTMPredictProba


def fingerprint(path):
    """Stream large checkpoint fingerprints without a second in-memory copy."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "size": path.stat().st_size}


def summarize(records):
    """Require all three replicas; report sample SD, never pick a test winner."""
    groups = defaultdict(list)
    for record in records:
        if record["stage"] == "final":
            groups[record["experiment"]["variant_id"]].append(record)
    rows = []
    for variant, replicas in sorted(groups.items()):
        replicas.sort(key=lambda r: r["experiment"]["training_seed"])
        if [r["experiment"]["training_seed"] for r in replicas] != [42, 43, 44]:
            raise ValueError(f"Incomplete or duplicate final replicas: {variant}")
        if len({r["context_id"] for r in replicas}) != 1:
            raise ValueError(f"Mixed contexts: {variant}")
        row = {"variant": variant, "identity": replicas[0]["experiment"]["variant"]}
        row["test"] = {}
        for metric in ("accuracy", "f1_macro", "f1_weighted"):
            values = [r["metrics"]["test"][metric] for r in replicas]
            if not all(np.isfinite(v) and 0 <= v <= 1 for v in values):
                raise ValueError("Invalid classification metric")
            row["test"][metric] = {
                "mean": statistics.mean(values),
                "sample_sd": statistics.stdev(values),
                "seeds": values,
            }
        sizes = {r["metrics"]["test"]["n"] for r in replicas}
        if len(sizes) != 1:
            raise ValueError("Different test sizes across replicas")
        row["test_n"] = sizes.pop()
        row["run_ids"] = [r["run_id"] for r in replicas]
        rows.append(row)
    return rows, groups


def paired_architectures(rows):
    """Describe paired B-minus-A differences over identical training seeds."""
    lookup = {r["variant"]: r for r in rows}
    pairs = []
    for row in rows:
        if row["identity"]["architecture"] != "b":
            continue
        a = lookup[row["variant"].replace("--b--", "--a--")]
        delta = {}
        for metric in row["test"]:
            values = [
                b - av
                for b, av in zip(
                    row["test"][metric]["seeds"], a["test"][metric]["seeds"], strict=True
                )
            ]
            delta[metric] = {
                "mean": statistics.mean(values),
                "sample_sd": statistics.stdev(values),
                "seeds": values,
            }
        pairs.append({"a": a["variant"], "b": row["variant"], "b_minus_a": delta})
    return pairs


def smoke(root, record):
    """Check one fixed test row per variant; this is not a quality benchmark."""
    dataset = record["experiment"]["variant"]["dataset_id"]
    checkpoint = root / record["checkpoint"]
    manifest = json.loads((root / record["history_directory"] / "manifest.json").read_text())
    if fingerprint(checkpoint) != manifest["outputs"]["model.pt"]:
        raise ValueError("Checkpoint changed after receipt")
    model = BiLSTMPredictProba.load(checkpoint, device=torch.device("cpu"))
    if model.run_id != record["run_id"] or model.dataset_id != dataset:
        raise ValueError("Loaded checkpoint identity differs")
    frame = pd.read_parquet(root / f"data/processed/{dataset}/test.parquet").head(2)
    texts = (
        frame.text.tolist()
        if get_dataset(dataset).task_type == "sentiment"
        else list(zip(frame.premise, frame.hypothesis))
    )
    probabilities = model.predict_proba(texts)
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    single = np.concatenate([model.predict_proba([text]) for text in texts])
    np.testing.assert_allclose(probabilities, single, atol=1e-5, rtol=1e-4)
    batch = model.encode_for_attribution([texts[0]])
    actual, _ = model.attribution_embeddings(batch)
    with torch.no_grad():
        adapter = model.attribution_logits(actual, batch).softmax(-1).numpy()[0]
    np.testing.assert_allclose(probabilities[0], adapter, atol=1e-5, rtol=1e-4)
    target = int(probabilities[0].argmax())
    explanations = []
    for steps in (32, 128):
        own = explain_ig(
            model, [texts[0]], backend="own", n_steps=steps, target=target, task=dataset
        )[0]
        assert np.isfinite(own.importances()).all()
        explanations.append(asdict(own))
        if steps == 32:
            reference = explain_ig(
                model, [texts[0]], backend="captum", n_steps=steps, target=target, task=dataset
            )[0]
            assert own.words() == reference.words()
            np.testing.assert_allclose(
                own.importances(), reference.importances(), atol=1e-5, rtol=1e-4
            )
            backend_error = float(
                np.max(np.abs(np.array(own.importances()) - reference.importances()))
            )
    # Numerical diagnostic on raw logits, not a claim about explanation quality.
    for steps in (512, 2048):
        if abs(explanations[-1]["metadata"]["convergence_delta"]) <= 0.01:
            break
        print(f"Refining IG: {record['experiment']['variant_id']} / {steps} steps", flush=True)
        refined = explain_ig(
            model, [texts[0]], backend="own", n_steps=steps, target=target, task=dataset
        )[0]
        assert np.isfinite(refined.importances()).all()
        explanations.append(asdict(refined))
    return {
        "variant": record["experiment"]["variant_id"],
        "run_id": record["run_id"],
        "checkpoint": record["checkpoint"],
        "checkpoint_fingerprint": fingerprint(checkpoint),
        "test_row_positions": [0, 1],
        "probabilities": probabilities.tolist(),
        "batch_single_max_difference": float(np.max(np.abs(probabilities - single))),
        "adapter_max_difference": float(np.max(np.abs(probabilities[0] - adapter))),
        "ig_backend_max_difference": backend_error,
        "ig_abs_logit_delta_tolerance": 0.01,
        "ig_within_tolerance": abs(explanations[-1]["metadata"]["convergence_delta"]) <= 0.01,
        "ig": explanations,
    }


def plot(rows, directory):
    """Export standalone scientific figures with individual seeds and sample SD."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, dataset in zip(axes.flat, ("sst2", "snli", "polemo2", "cdsc_e"), strict=True):
        subset = [r for r in rows if r["identity"]["dataset_id"] == dataset]
        for i, row in enumerate(subset):
            values = np.array(row["test"]["f1_macro"]["seeds"]) * 100
            ax.scatter([i - 0.08, i, i + 0.08], values, color="#52788e", s=24)
            ax.errorbar(
                i,
                values.mean(),
                yerr=values.std(ddof=1),
                fmt="D",
                color="#182f40",
                capsize=5,
                markersize=4,
            )
        ax.set_xticks(
            range(len(subset)),
            [
                r["identity"]["architecture"].upper() + " / " + r["identity"]["embedding"]
                for r in subset
            ],
            rotation=30,
            ha="right",
        )
        ax.set_title(get_dataset(dataset).title)
        ax.set_ylabel("Test macro-F1 (%)")
        ax.set_xlabel("Architecture / embedding")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "BiLSTM: test quality across seeds 42, 43, 44\n"
        "Dots: individual seeds; diamond: mean; bars: sample SD (not CI)\n"
        "Source: verified 41462daecf32 bundle, all 45 final replicas"
    )
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"bilstm_test_macro_f1.{extension}", dpi=160)
    plt.close(fig)


def main():
    """Export the descriptive comparison and numerical checks without training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restored-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.restored_root.resolve()
    receipt = json.loads((ROOT / "results/bilstm_training_import_verification.json").read_text())
    if not receipt["complete"] or root != Path(receipt["restored_root"]):
        raise ValueError("Require the verified receipt root")
    records = [
        json.loads(p.read_text())
        for p in (root / "results/experiments").glob("*/runs/*/result.json")
    ]
    rows, groups = summarize(records)
    if len(rows) != 15:
        raise ValueError("Require all 15 variants")
    summary = {
        "bundle_id": receipt["bundle_id"],
        "seeds": [42, 43, 44],
        "scope": (
            "descriptive final test comparison; n=3 training seeds, SD not CI; "
            "no significance claims"
        ),
        "variants": rows,
        "paired_architectures": paired_architectures(rows),
    }
    (ROOT / "results/bilstm_training_comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    plot(rows, ROOT / "results/figures/bilstm-training")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    proof = {
        "device": "cpu",
        "torch": torch.__version__,
        "seed": 42,
        "scope": (
            "two fixed test rows for predictions, first row for IG per variant; "
            "no full XAI evaluation"
        ),
        "models": [],
    }
    for variant, replicas in sorted(groups.items()):
        proof["models"].append(smoke(root, replicas[0]))
        print(f"Verified prediction/IG: {variant}", flush=True)
    proof["complete"] = True
    proof["ig_all_within_tolerance"] = all(m["ig_within_tolerance"] for m in proof["models"])
    (ROOT / "results/bilstm_trained_models_smoke_verification.json").write_text(
        json.dumps(proof, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
