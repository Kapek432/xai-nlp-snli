"""Read immutable, committed XAI publications without models or original datasets."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from common.experiments import ExperimentIdentity, ModelVariant
from common.tasks import get_dataset
from eval.explanation_store import digest, example_filename, validate_payload
from scripts.package_colab_stage3 import _history_files


@dataclass
class PublishedJob:
    """Verified example-level scores and exact files binding one published execution."""

    directory: Path
    definition: dict
    summary: dict
    examples: dict[str, dict]
    scores: dict[tuple[str, float, str], dict[str, float]]
    inputs: dict[Path, dict]


def _read(path: Path, inputs: dict, expected: dict | None = None) -> bytes:
    payload = path.read_bytes()
    info = {"sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}
    if expected is not None and info != expected:
        raise ValueError(f"Published artifact SHA-256 mismatch: {path.name}")
    inputs[path] = info
    return payload


def load_published_job(directory: Path, *, include_attributions: bool = False) -> PublishedJob:
    """Verify committed history and reduce JSONL to ID-level scores for statistics.

    Args:
        directory: Job namespace containing canonical outputs and its immutable history.
        include_attributions: Retain the validated word attributions in each example.

    Returns:
        Validated definition, scope, input fingerprints and one value per ID/condition.
        Progress files, model weights and the original cohort are not required.

    Raises:
        ValueError: If publication, identity, records or metric coverage are inconsistent.
    """
    directory = directory.resolve()
    inputs = {}
    try:
        manifest = json.loads(_read(directory / "explanation_evaluation_run.json", inputs))
        if (
            manifest.get("kind") != "explanation_evaluation"
            or manifest.get("status") != "completed"
        ):
            raise ValueError("Only completed published explanation jobs can be analyzed")
        run_id = manifest["run_id"]
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
            raise ValueError("Unsafe published run ID")
        history = directory / "runs" / run_id
        if json.loads(_read(history / "manifest.json", inputs)) != manifest:
            raise ValueError("Canonical and historical manifests differ")
        _history_files(history, manifest)
        for prefix, field in [("source", "source_fingerprints"), ("", "outputs")]:
            for name, info in manifest[field].items():
                inputs[history / prefix / name] = info
        definition = manifest["experiment"]
        identity = ExperimentIdentity(
            definition["protocol_id"],
            ModelVariant(**definition["variant"]),
            definition["training_seed"],
            definition["phase"],
            definition["method"],
            definition["method_seed"],
            definition["cohort_id"],
            definition["checkpoint_sha256"],
            parameters=definition["parameters"],
        )
        if identity.to_dict() != definition or definition["phase"] != "xai":
            raise ValueError("Published experiment identity mismatch")
        summary = json.loads(
            _read(directory / "summary.json", inputs, manifest["outputs"]["summary.json"])
        )
        raw_records = _read(
            directory / "examples.jsonl", inputs, manifest["outputs"]["examples.jsonl"]
        )
        for name in (
            "experiment_id",
            "checkpoint_sha256",
            "training_seed",
            "method",
            "method_seed",
            "cohort_id",
        ):
            if summary.get(name) != definition[name]:
                raise ValueError("Published summary differs from experiment identity")
        if summary.get("run_id") != run_id or summary.get("complete") is not True:
            raise ValueError("Published summary is incomplete")
        parameters = definition["parameters"]
        if summary.get("scope") != parameters["scope"] or summary["scope"] not in {
            "full",
            "slow",
            "diagnostic",
        }:
            raise ValueError("Published scope mismatch")
        examples, scores, expected = {}, {}, []
        spec = get_dataset(definition["variant"]["dataset_id"])
        for index, line in enumerate(raw_records.splitlines()):
            payload = json.loads(line)
            example = {
                name: payload[name]
                for name in ("example_index", "example_id", "input_sha256", "label")
            }
            if (
                type(example["example_index"]) is not int
                or example["example_index"] != index
                or not isinstance(example["example_id"], str)
                or not example["example_id"].strip()
                or example["example_id"] in examples
                or not isinstance(example["input_sha256"], str)
                or not re.fullmatch(r"[a-f0-9]{64}", example["input_sha256"])
                or type(example["label"]) is not int
                or example["label"] not in spec.label_names
            ):
                raise ValueError("Invalid or duplicated published example identity")
            validate_payload(payload, example, definition)
            target = payload["explanation"]["metadata"]["target_index"]
            if type(target) is not int or target not in spec.label_names:
                raise ValueError("Invalid published target class")
            probability = payload["records"][0]["original_target_probability"]
            examples[example["example_id"]] = {
                **example,
                "target_index": target,
                "original_target_probability": probability,
            }
            if include_attributions:
                examples[example["example_id"]]["attributions"] = payload["explanation"][
                    "attributions"
                ]
            expected.append(example)
            for row in payload["records"]:
                if (
                    row.get("input_sha256") != example["input_sha256"]
                    or row.get("training_seed") != definition["training_seed"]
                    or row.get("training_run_id") != parameters["training_run_id"]
                ):
                    raise ValueError("Metric provenance differs from the published example")
                if row.get("task") != spec.id or row["original_target_probability"] != probability:
                    raise ValueError("Metric task or original probability mismatch")
                for metric in ("comprehensiveness", "sufficiency"):
                    key = (row["removal"], float(row["k_percent"]), metric)
                    scores.setdefault(key, {})[example["example_id"]] = float(row[metric])
        count = len(examples)
        if (
            count == 0
            or summary.get("evaluated_n") != count
            or type(summary.get("cohort_n")) is not int
            or summary["cohort_n"] < count
        ):
            raise ValueError("Published example count mismatch")
        expected_complete = summary["scope"] != "diagnostic" and count == summary["cohort_n"]
        if summary.get("cohort_complete") is not expected_complete:
            raise ValueError("Published cohort completeness mismatch")
        if digest(expected) != parameters["selected_examples_sha256"]:
            raise ValueError("Published IDs/inputs differ from the bound cohort selection")
        names = {example_filename(e["example_index"], e["example_id"]) for e in expected}
        if set(summary["example_files"]) != names:
            raise ValueError("Published progress index mismatch")
        return PublishedJob(directory, definition, summary, examples, scores, inputs)
    except (OSError, KeyError, TypeError, IndexError) as error:
        raise ValueError("Missing or malformed completed published job") from error
