"""Export final training metrics for the web app from verified research artifacts.

Run from the repository root with python -m scripts.export_web_model_metrics.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from eval.xai_figure_data import fingerprint

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METRICS = ("accuracy", "f1_macro", "f1_weighted")
SEEDS = (42, 43, 44)
EMBEDDINGS = {"scratch": "scratch", "fasttext": "fastText", "glove": "GloVe"}


def _read(path):
    return json.loads(path.read_text())


def _metric_rows(dataset, model, label, family, seed, run_id, metrics):
    for split, values in metrics.items():
        yield {
            "dataset_id": dataset,
            "model": model,
            "display_name": label,
            "family": family,
            "split": split,
            "seed": seed,
            "run_id": run_id,
            **{key: values[key] for key in (*METRICS, "n")},
        }


def _bilstm_rows():
    proof = _read(RESULTS / "bilstm_training_import_verification.json")
    summary = _read(RESULTS / "bilstm_training_comparison.json")
    if not proof["complete"] or proof["bundle_id"] != summary["bundle_id"]:
        raise ValueError("BiLSTM summary is not bound to the completed import")
    if summary["seeds"] != list(SEEDS) or len(summary["variants"]) != 15:
        raise ValueError("Expected 15 BiLSTM variants and three final seeds")
    root = RESULTS / "large" / f"bilstm_training_received_{proof['bundle_id'][:12]}"
    paths = {p.parent.name: p for p in root.glob("results/experiments/*/runs/*/result.json")}
    for variant in summary["variants"]:
        identity = variant["identity"]
        dataset, architecture, embedding = (
            identity[key] for key in ("dataset_id", "architecture", "embedding")
        )
        architecture_label = f" {architecture.upper()}" if architecture in {"a", "b"} else ""
        label = f"BiLSTM{architecture_label} · {EMBEDDINGS[embedding]}"
        for index, (seed, run_id) in enumerate(zip(SEEDS, variant["run_ids"], strict=True)):
            path = paths[run_id]
            manifest = _read(path.with_name("manifest.json"))
            run = _read(path)
            test = run["metrics"]["test"]
            if (
                manifest["status"] != "completed"
                or manifest["seed"] != seed
                or manifest["outputs"]["result.json"] != fingerprint(path)
                or run["run_id"] != run_id
                or run["stage"] != "final"
                or run["experiment"]["variant"] != identity
                or test["n"] != variant["test_n"]
                or any(test[key] != variant["test"][key]["seeds"][index] for key in METRICS)
            ):
                raise ValueError(f"BiLSTM metrics differ from the verified run: {run_id}")
            yield from _metric_rows(
                dataset, variant["variant"], label, "bilstm", seed, run_id, run["metrics"]
            )


def verified_transformer_runs():
    """Yield the final Transformer runs from the verified training archives."""
    proof_path = RESULTS / "transformer_training_archives_verification.json"
    receipt = _read(RESULTS / "transformer_training_local_import.json")
    if fingerprint(proof_path)["sha256"] != receipt["verification_report_sha256"]:
        raise ValueError("Transformer archive verification has changed")
    for dataset, info in _read(proof_path)["datasets"].items():
        if sorted(run["seed"] for run in info["runs"]) != list(SEEDS):
            raise ValueError(f"Unexpected Transformer run matrix for {dataset}")
        for run in sorted(info["runs"], key=lambda row: row["seed"]):
            yield dataset, run


def _transformer_rows():
    for dataset, run in verified_transformer_runs():
        family = "distilbert" if dataset in {"sst2", "snli"} else "herbert"
        label = "DistilBERT" if family == "distilbert" else "HerBERT"
        yield from _metric_rows(
            dataset,
            f"{dataset}--{family}",
            label,
            family,
            run["seed"],
            run["run_id"],
            run["metrics"],
        )


def main():
    """Write one row per recorded final model, seed and split."""
    rows = [*_bilstm_rows(), *_transformer_rows()]
    with (RESULTS / "stage3_final_model_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
