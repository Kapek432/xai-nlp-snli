"""Verify saved Transformer IG ablations and export the dashboard results."""

from __future__ import annotations

import argparse
import json
import math

from common.config import PROJECT_ROOT
from common.runs import _write_json, fingerprint_files
from scripts.evaluate_transformer_ig_ablations import K_VALUES, MODELS, REMOVALS, _summarize

INPUT = PROJECT_ROOT / "results/large/transformer_ig_ablations"
RUNNER = "scripts/evaluate_transformer_ig_ablations.py"
# Historical validation runs predate the independent test protocol.
VALIDATION_RUNNER = {
    "sha256": "3a5d38f4b35bcbd809e2d90dc58f74f3c07436f1f605e680003791c2f9b3936d",
    "size": 10411,
}
EXPECTED_N = {"sst2": 16, "snli": 24, "polemo2": 32, "cdsc_e": 24}
EXPECTED_KEYS = {
    "reference",
    "baseline:zero",
    "baseline:mean_training_embedding",
    "aggregation:mean",
    "aggregation:max",
    "score:probability",
    *(f"n_steps:{n}" for n in (16, 32, 64, 128)),
}


def _validate(
    report: dict, dataset: str, per_class: int, runner: dict, *, split: str = "val"
) -> dict:
    expected_keys = EXPECTED_KEYS | (
        {"embedding_reduction:signed_max"} if split == "test" else set()
    )
    accepted_runners = [runner, VALIDATION_RUNNER] if split == "val" else [runner]
    if (
        report["dataset"] != dataset
        or report["model"] != MODELS[dataset]
        or report["split"] != split
        or report["sample_seed"] != 42
        or report["per_class"] != per_class
        or report["inputs"][RUNNER] not in accepted_runners
        or set(report["records"]) != expected_keys
    ):
        raise ValueError(f"Unexpected ablation protocol for {dataset}")
    examples = {case["id"]: (case["label"], case["target"]) for case in report["examples"]}
    expected_n = EXPECTED_N[dataset] * per_class // 8
    labels = {label for label, _ in examples.values()}
    if (
        len(examples) != len(report["examples"])
        or len(examples) != expected_n
        or any(sum(gold == label for gold, _ in examples.values()) != per_class for label in labels)
    ):
        raise ValueError(f"Unexpected {split} cohort for {dataset}")
    expected_rows = {
        (case, removal, k) for case in examples for removal in REMOVALS for k in K_VALUES
    }
    reference = report["records"]["reference"]["settings"]
    if reference != {"baseline": "pad", "aggregation": "sum", "score": "logit", "n_steps": 50}:
        raise ValueError(f"Unexpected reference for {dataset}")
    for name, group in report["records"].items():
        factor, _, value = name.partition(":")
        expected_settings = (
            reference
            if name == "reference"
            else {
                **reference,
                factor: int(value) if factor == "n_steps" else value,
            }
        )
        if group["settings"] != expected_settings:
            raise ValueError(f"Unexpected condition {dataset} {name}")
        if (
            len(group["ig"]) != len(examples)
            or {r["example_id"]: r["target_index"] for r in group["ig"]}
            != {case: target for case, (_, target) in examples.items()}
            or len(group["metrics"]) != len(expected_rows)
            or {(r["example_id"], r["removal"], r["k_percent"]) for r in group["metrics"]}
            != expected_rows
        ):
            raise ValueError(f"Incomplete matched records for {dataset} {name}")
        for row in group["metrics"]:
            original = row["original_target_probability"]
            if row["target_index"] != examples[row["example_id"]][1] or not (
                math.isclose(row["comprehensiveness"], original - row["removed_target_probability"])
                and math.isclose(row["sufficiency"], original - row["retained_target_probability"])
            ):
                raise ValueError(f"Metric or class differs for {dataset} {name}")
    if _summarize(report["records"]) != report["summary"]:
        raise ValueError(f"Stored contrasts differ from matched records for {dataset}")
    return examples


def _export_test_summary(runner):
    sources = [INPUT / f"test_per_class_8/{dataset}.json" for dataset in MODELS]
    datasets = {}
    for dataset, source in zip(MODELS, sources, strict=True):
        report = json.loads(source.read_text())
        examples = _validate(report, dataset, 8, runner, split="test")
        groups = report["records"]
        for reference, reduced in zip(
            groups["reference"]["ig"], groups["embedding_reduction:signed_max"]["ig"], strict=True
        ):
            if any(
                reference[key] != reduced[key]
                for key in ("example_id", "output_delta", "attribution_sum", "convergence_delta")
            ):
                raise ValueError(f"Embedding reduction changed raw IG completeness for {dataset}")
        reference_selections = {
            (row["example_id"], row["k_percent"]): set(row["selected_indices"])
            for row in groups["reference"]["metrics"]
            if row["removal"] == "delete"
        }
        changed_at_20 = sum(
            reference_selections[row["example_id"], 20] != set(row["selected_indices"])
            for row in groups["embedding_reduction:signed_max"]["metrics"]
            if row["removal"] == "delete" and row["k_percent"] == 20
        )
        datasets[dataset] = {
            "n": len(examples),
            "embedding_reduction_changed_top20_n": changed_at_20,
            "checkpoint_run_id": report["checkpoint_run_id"],
            "conditions": {
                key: {
                    **group,
                    "metrics": [point for point in group["metrics"] if point["k_percent"] == 20],
                }
                for key, group in report["summary"].items()
            },
        }
    _write_json(
        PROJECT_ROOT / "results/transformer_ig_test_ablations.json",
        dict(
            split="test",
            per_class=8,
            sources=fingerprint_files(sources, PROJECT_ROOT),
            datasets=datasets,
        ),
    )


def main() -> None:
    """Export 10 conditions for each dataset after replaying the saved contrasts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-summary", action="store_true")
    args = parser.parse_args()
    runner = fingerprint_files([PROJECT_ROOT / RUNNER], PROJECT_ROOT)[RUNNER]
    if args.test_summary:
        _export_test_summary(runner)
        return
    sources = [INPUT / f"val_per_class_{n}/{dataset}.json" for dataset in MODELS for n in (2, 8)]
    fingerprints = fingerprint_files(sources, PROJECT_ROOT)
    datasets = []
    for dataset, model in MODELS.items():
        pilot_path, full_path = (INPUT / f"val_per_class_{n}/{dataset}.json" for n in (2, 8))
        pilot, full = (json.loads(path.read_text()) for path in (pilot_path, full_path))
        small = _validate(pilot, dataset, 2, runner)
        large = _validate(full, dataset, 8, runner)
        if any(
            pilot[key] != full[key]
            for key in (
                "inputs",
                "versions",
                "checkpoint_run_id",
                "backend",
                "integration",
                "training_content_tokens",
                "device",
            )
        ) or any(large.get(case) != labels for case, labels in small.items()):
            raise ValueError(f"Expanded validation is inconsistent with the pilot for {dataset}")
        conditions = []
        for name, group in full["summary"].items():
            points = [
                {
                    **point,
                    "delta_vs_reference": {
                        key: point["delta_vs_reference"][key]
                        for key in ("estimate", "lower", "upper")
                    },
                }
                for point in group["metrics"]
            ]
            conditions.append(dict(id=name, **{**group, "metrics": points}))
        datasets.append(
            dict(id=dataset, model=model, n=len(large), pilot_n=len(small), conditions=conditions)
        )
    target = PROJECT_ROOT / "web/public/xai-ig-ablations.json"
    _write_json(target, dict(split="val", per_class=8, datasets=datasets, sources=fingerprints))


if __name__ == "__main__":
    main()
