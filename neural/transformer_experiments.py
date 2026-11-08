"""Versioned transformer tuning and final training, with validated completed-job reuse."""

from __future__ import annotations

import copy
import gc
import hashlib
import importlib.metadata
import itertools
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from common.config import PROJECT_ROOT
from common.experiments import ExperimentIdentity, ModelVariant
from common.runs import ExperimentRun, _write_json, fingerprint_files
from common.seed import set_seed
from common.tasks import get_dataset
from data_io.transformer_splits import load_transformer_splits
from data_io.validation import validate_split_separation
from neural.transformer_training import evaluate_transformer, fit_transformer, frame_inputs
from scripts.package_colab_stage3 import _history_files

ModelFactory = Callable[[str, dict[str, str], int], tuple[PreTrainedModel, PreTrainedTokenizerBase]]
SOURCES = (
    "neural/transformer_training.py",
    "neural/transformer_experiments.py",
    "neural/transformer.py",
    "neural/transformer_encoding.py",
    "neural/attribution.py",
    "common/words.py",
    "common/seed.py",
    "common/tasks.py",
    "common/experiments.py",
    "common/runs.py",
    "data_io/transformer_splits.py",
    "data_io/validation.py",
)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _relative(path: Path) -> str:
    resolved = path.resolve()
    return (
        str(resolved.relative_to(PROJECT_ROOT))
        if resolved.is_relative_to(PROJECT_ROOT)
        else str(resolved)
    )


def _resolve(value: str, results: Path) -> Path:
    path = Path(value)
    path = path if path.is_absolute() else PROJECT_ROOT / path
    if not path.resolve().is_relative_to(results.resolve()):
        raise ValueError("Training artifact lies outside configured results")
    return path


def _source(config: dict[str, Any], dataset_id: str) -> dict[str, str]:
    source = config["transformer"]["sources"][get_dataset(dataset_id).language]
    if not re.fullmatch(r"[0-9a-f]{40}", source.get("revision", "")):
        raise ValueError("Model revision must be a pinned full commit SHA")
    return dict(source)


def create_pretrained(
    dataset_id: str, source: dict[str, str], seed: int
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Initialize a canonical classification head on a pinned base encoder.

    Args:
        dataset_id: Target classification schema.
        source: Repository ID and immutable revision.
        seed: Seed applied before random classification-head initialization.

    Returns:
        Native model and fast tokenizer, ready for project fine-tuning.
    """
    set_seed(seed)
    spec = get_dataset(dataset_id)
    options = {"revision": source["revision"], "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(source["repo_id"], **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        source["repo_id"],
        num_labels=len(spec.labels),
        id2label=spec.label_names,
        label2id={label: index for index, label in spec.label_names.items()},
        attn_implementation="eager",
        ignore_mismatched_sizes=True,
        **options,
    )
    return model.float(), tokenizer


def tuning_grid(config: dict[str, Any], dataset_id: str) -> list[dict[str, Any]]:
    """Expand the same search budget per dataset without consulting test results.

    Args:
        config: Non-secret training settings and candidate axes.
        dataset_id: Dataset whose length candidates and selection metric apply.

    Returns:
        Complete learning-rate/decay/length Cartesian product.
    """
    settings = config["transformer"]
    dataset = settings["datasets"][dataset_id]
    grid = []
    for lr, decay, length in itertools.product(
        settings["tuning"]["learning_rate"],
        settings["tuning"]["weight_decay"],
        dataset["max_lengths"],
    ):
        grid.append(
            {
                **settings["defaults"],
                "learning_rate": lr,
                "weight_decay": decay,
                "max_len": length,
                "selection_metric": dataset["selection_metric"],
                "epochs": settings["tuning"]["epochs"],
                "patience": settings["tuning"]["patience"],
            }
        )
    if not grid:
        raise ValueError("Tuning grid cannot be empty")
    return grid


def _context(
    config: dict[str, Any],
    dataset_id: str,
    inputs: list[Path],
    injected: bool,
    device: torch.device,
) -> dict[str, Any]:
    if device.type not in {"cpu", "cuda"} or (
        device.type == "cuda" and not torch.cuda.is_available()
    ):
        raise RuntimeError("Requested CUDA/CPU training device is unavailable")
    return {
        "requested_device": device.type,
        "source": _source(config, dataset_id),
        "data_fingerprints": fingerprint_files(inputs, PROJECT_ROOT),
        "implementation": fingerprint_files(
            [PROJECT_ROOT / name for name in SOURCES], PROJECT_ROOT
        ),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "tokenizers")
        },
        "factory": "injected" if injected else "pretrained",
    }


def _identity(
    config: dict[str, Any], dataset_id: str, seed: int, parameters: dict[str, Any]
) -> ExperimentIdentity:
    spec = get_dataset(dataset_id)
    variant = ModelVariant(
        dataset_id,
        "distilbert" if spec.language == "en" else "herbert",
        "text" if spec.task_type == "sentiment" else "pair",
        "pretrained",
    )
    return ExperimentIdentity(
        config["experiment_protocol"]["id"], variant, seed, "train", parameters=parameters
    )


def _completed(
    config: dict[str, Any], identity: ExperimentIdentity, kind: str, inputs: list[Path]
) -> dict[str, Any] | None:
    namespace = Path(config["paths"]["results"]) / "experiments" / identity.experiment_id
    index = namespace / f"{kind}_run.json"
    if not index.exists():
        return None
    manifest = json.loads(index.read_text())
    if manifest.get("status") != "completed" or manifest.get("experiment") != identity.to_dict():
        raise ValueError("Completed experiment identity mismatch")
    run_id = manifest.get("run_id", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid completed run ID")
    directory = namespace / "runs" / run_id
    if json.loads((directory / "manifest.json").read_text()) != manifest:
        raise ValueError("Run manifest mismatch")
    if manifest["inputs"] != fingerprint_files(inputs, PROJECT_ROOT):
        raise ValueError("Completed input fingerprint mismatch")
    _history_files(directory, manifest)
    result = json.loads((directory / "result.json").read_text())
    return result


def _release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_job(
    config: dict[str, Any],
    dataset_id: str,
    seed: int,
    parameters: dict[str, Any],
    splits: dict,
    inputs: list[Path],
    context: dict[str, Any],
    device: torch.device,
    factory: ModelFactory,
    *,
    final: bool,
    resume: bool,
    selection: dict | None = None,
) -> dict[str, Any]:
    definition = {
        "purpose": "final" if final else "tuning",
        "context": context,
        "hyperparameters": parameters,
        "selection_run_id": selection["run_id"] if selection else None,
    }
    identity = _identity(config, dataset_id, seed, definition)
    kind = "transformer_train" if final else "transformer_tuning_trial"
    cached = _completed(config, identity, kind, inputs) if resume else None
    if cached is not None:
        return cached
    settings = copy.deepcopy(config)
    settings["seed"] = seed
    with ExperimentRun(
        PROJECT_ROOT, Path(config["paths"]["results"]), kind, settings, inputs, experiment=identity
    ) as run:
        set_seed(seed)
        model, tokenizer = factory(dataset_id, context["source"], seed)
        wrapper, fit = fit_transformer(
            model.float(),
            tokenizer,
            splits,
            dataset_id=dataset_id,
            hparams=parameters,
            seed=seed,
            run_id=run.run_id,
            device=device,
        )
        wrapper.model_source, wrapper.source_revision = (
            context["source"]["repo_id"],
            context["source"]["revision"],
        )
        result = {
            "dataset_id": dataset_id,
            "run_id": run.run_id,
            "experiment_id": identity.experiment_id,
            "history_directory": _relative(run.directory),
            "seed": seed,
            "fit": fit,
            "hyperparameters": parameters,
            "context": context,
            "selection_split": "val",
            "selection_run_id": selection["run_id"] if selection else None,
            "device": device.type,
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        }
        artifacts = {}
        if final:
            checkpoint = run.directory / "checkpoint"
            wrapper.save(checkpoint)
            result["checkpoint_path"] = _relative(checkpoint)
            test, _ = load_transformer_splits(
                Path(config["paths"]["data_processed"]) / dataset_id, dataset_id, ("test",)
            )
            all_splits = {**splits, **test}
            columns = (
                ["text"]
                if get_dataset(dataset_id).task_type == "sentiment"
                else ["premise", "hypothesis"]
            )
            validate_split_separation(all_splits, columns=columns)
            result["metrics"] = {
                name: evaluate_transformer(wrapper, frame) for name, frame in all_splits.items()
            }
            result["coverage"] = {
                name: _coverage(wrapper, frame, dataset_id)
                for name, frame in all_splits.items()
                if name != "train"
            }
            artifacts.update({p: p for p in checkpoint.rglob("*") if p.is_file()})
        output = run.directory / "result.json"
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        artifacts[output] = run.results_dir / "result.json"
        run.publish(artifacts)
        del model, tokenizer, wrapper
    _release()
    return result


def _coverage(wrapper: Any, frame: Any, dataset_id: str) -> dict[str, Any]:
    texts = frame_inputs(frame, dataset_id)
    counts = []
    for start in range(0, len(texts), wrapper.batch_size):
        counts.extend(wrapper.input_coverage(texts[start : start + wrapper.batch_size]))
    truncated = sum(item["truncated"] for item in counts)
    return {
        "n": len(counts),
        "truncated_n": truncated,
        "truncated_fraction": truncated / len(counts),
        "max_len": wrapper.max_len,
    }


def _selection_path(config: dict[str, Any], dataset_id: str) -> Path:
    return Path(config["paths"]["results"]) / "transformer_training" / dataset_id / "selection.json"


def tune_transformer(
    config: dict[str, Any],
    dataset_id: str,
    device: torch.device,
    *,
    model_factory: ModelFactory | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Run the full validation grid, reusing only hash-verified completed trials.

    Args:
        config: Project training configuration.
        dataset_id: Dataset to tune without reading test.parquet.
        device: Explicit training device.
        model_factory: Optional injected model factory for offline integration tests.
        resume: Reuse completed exact-context trials and selection.

    Returns:
        Selected parameters and the immutable trial provenance.
    """
    directory = Path(config["paths"]["data_processed"]) / dataset_id
    splits, inputs = load_transformer_splits(directory, dataset_id)
    context = _context(config, dataset_id, inputs, model_factory is not None, device)
    grid = tuning_grid(config, dataset_id)
    seed = config["transformer"]["tuning"]["seed"]
    selection_context = _digest({"context": context, "grid": grid, "seed": seed})
    path = _selection_path(config, dataset_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = path.with_name("tuning_progress.json")
    old_progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    previous_completed = 0
    if resume and old_progress:
        if old_progress.get("context_digest") != selection_context:
            raise ValueError("Tuning context changed; use --no-resume for a new tuning protocol")
        previous_completed = len(old_progress["trials"])
    if resume and path.exists():
        old = json.loads(path.read_text())
        if old.get("context_digest") != selection_context:
            raise ValueError("Selection context changed; use --no-resume for a new tuning protocol")
    trials = []
    for parameters in grid:
        trial = _run_job(
            config,
            dataset_id,
            seed,
            parameters,
            splits,
            inputs,
            context,
            device,
            model_factory or create_pretrained,
            final=False,
            resume=resume,
        )
        trials.append(trial)
        if len(trials) < previous_completed:
            continue
        _write_json(
            progress_path,
            {
                "schema_version": 1,
                "dataset_id": dataset_id,
                "context_digest": selection_context,
                "grid": grid,
                "selection_split": "val",
                "trials": trials,
                "complete": len(trials) == len(grid),
            },
        )
    if resume and path.exists():
        old = json.loads(path.read_text())
        if old["context_digest"] == selection_context and [t["run_id"] for t in old["trials"]] == [
            t["run_id"] for t in trials
        ]:
            _validate_selection_history(old, Path(config["paths"]["results"]))
            return old
    metric = grid[0]["selection_metric"]
    best = max(range(len(trials)), key=lambda i: trials[i]["fit"]["best_validation"][metric])
    with ExperimentRun(PROJECT_ROOT, path.parent, "transformer_selection", config, inputs) as run:
        result = {
            "dataset_id": dataset_id,
            "selection_split": "val",
            "context_digest": selection_context,
            "context": context,
            "grid": grid,
            "run_id": run.run_id,
            "history_directory": _relative(run.directory),
            "best_trial": best,
            "selected_hyperparameters": trials[best]["hyperparameters"],
            "trials": trials,
        }
        output = run.directory / "selection.json"
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        run.publish({output: path})
    return result


def _validate_selection_history(selection: dict[str, Any], results: Path) -> None:
    directory = _resolve(selection["history_directory"], results)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("status") != "completed":
        raise ValueError("Incomplete validation selection run")
    _history_files(directory, manifest)
    if json.loads((directory / "selection.json").read_text()) != selection:
        raise ValueError("Validation selection report hash mismatch")


def train_selected_transformer(
    config: dict[str, Any],
    dataset_id: str,
    seed: int,
    device: torch.device,
    *,
    model_factory: ModelFactory | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Retrain selected settings on train/val and evaluate the frozen checkpoint on test.

    Args:
        config: Project settings with final budget and training seeds.
        dataset_id: Dataset with a completed validation selection.
        seed: One of the declared independent training seeds.
        device: Explicit training device.
        model_factory: Optional offline-test factory.
        resume: Reuse a completed exact-context final run after validating all outputs.

    Returns:
        Final metrics and an absolute checkpoint path for the current project location.

    Raises:
        ValueError: If selection provenance no longer matches current data/configuration.
    """
    if seed not in config["experiment_protocol"]["training_seeds"]:
        raise ValueError("Seed is outside the declared training protocol")
    directory = Path(config["paths"]["data_processed"]) / dataset_id
    splits, inputs = load_transformer_splits(directory, dataset_id)
    context = _context(config, dataset_id, inputs, model_factory is not None, device)
    selection = json.loads(_selection_path(config, dataset_id).read_text())
    expected = _digest(
        {
            "context": context,
            "grid": tuning_grid(config, dataset_id),
            "seed": config["transformer"]["tuning"]["seed"],
        }
    )
    if selection.get("context_digest") != expected or selection.get("selection_split") != "val":
        raise ValueError("Validation selection fingerprints/configuration no longer match")
    _validate_selection_history(selection, Path(config["paths"]["results"]))
    parameters = {
        **selection["selected_hyperparameters"],
        "epochs": config["transformer"]["defaults"]["epochs"],
        "patience": config["transformer"]["defaults"]["patience"],
    }
    inputs += [directory / "test.parquet", _selection_path(config, dataset_id)]
    result = _run_job(
        config,
        dataset_id,
        seed,
        parameters,
        splits,
        inputs,
        context,
        device,
        model_factory or create_pretrained,
        final=True,
        resume=resume,
        selection=selection,
    )
    result = copy.deepcopy(result)
    result["checkpoint_path"] = str(
        _resolve(result["checkpoint_path"], Path(config["paths"]["results"]))
    )
    return result


def record_training_session(
    config: dict[str, Any],
    dataset_id: str,
    selection: dict[str, Any],
    final: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Update the portable progress index only from validated completed run histories.

    Args:
        config: Project settings and declared final seeds.
        dataset_id: Dataset whose session is being updated.
        selection: Completed validation-only selection.
        final: Optional newly completed final run.

    Returns:
        Partial or complete index referencing immutable histories and checkpoints.
    """
    results = Path(config["paths"]["results"])
    _validate_selection_history(selection, results)
    path = _selection_path(config, dataset_id).with_name("session.json")
    previous = json.loads(path.read_text()) if path.exists() else {}
    finals = (
        previous.get("finals", {})
        if previous.get("selection_run_id") == selection["run_id"]
        else {}
    )
    if final is not None:
        directory = _resolve(final["history_directory"], results)
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest.get("status") != "completed" or manifest.get("kind") != "transformer_train":
            raise ValueError("Only completed final training may update a session")
        _history_files(directory, manifest)
        canonical = json.loads((directory / "result.json").read_text())
        if (
            canonical["dataset_id"] != dataset_id
            or canonical["selection_run_id"] != selection["run_id"]
        ):
            raise ValueError("Training and validation selection identities disagree")
        finals[str(canonical["seed"])] = {
            k: canonical[k]
            for k in (
                "run_id",
                "experiment_id",
                "history_directory",
                "checkpoint_path",
                "seed",
                "device",
            )
        }
    session = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "selection_run_id": selection["run_id"],
        "selection_path": _relative(_selection_path(config, dataset_id)),
        "finals": finals,
        "expected_seeds": config["experiment_protocol"]["training_seeds"],
        "complete": set(finals)
        == {str(s) for s in config["experiment_protocol"]["training_seeds"]},
    }
    _write_json(path, session)
    return session
