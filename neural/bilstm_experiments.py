"""Validation-selected, namespaced BiLSTM embedding experiments."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import itertools
import json
import platform
import re
from pathlib import Path
from typing import Any

import torch

from common.config import PROJECT_ROOT
from common.experiments import ExperimentIdentity, ModelVariant
from common.runs import ExperimentRun, _write_json, fingerprint_files
from common.tasks import get_dataset
from data_io.transformer_splits import load_transformer_splits
from data_io.validation import validate_split_separation
from neural.bilstm import BiLSTMPredictProba
from neural.training import TextClassDataset, collate_batch, evaluate_loader, train_bilstm

SOURCES = [
    "neural/bilstm_experiments.py",
    "neural/bilstm.py",
    "neural/training.py",
    "neural/embeddings.py",
    "neural/vocab.py",
    "neural/tokenizer.py",
    "neural/encoding.py",
    "neural/attribution.py",
    "common/experiments.py",
    "common/runs.py",
    "data_io/transformer_splits.py",
    "data_io/validation.py",
    "common/tasks.py",
    "scripts/run_bilstm_variants.py",
]


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def project_path(value: str | Path) -> Path:
    """Resolve an internal path without accepting escape from the current project."""
    path = Path(value)
    resolved = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
    if not resolved.is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError("Portable training paths must remain inside the project")
    return resolved


def relative_path(value: str | Path) -> str:
    """Return a root-independent training artifact or input path."""
    return project_path(value).relative_to(PROJECT_ROOT.resolve()).as_posix()


def training_runtime(device: torch.device) -> dict:
    """Record numerical runtime settings that must agree when trials are resumed."""
    return {
        "python": platform.python_version(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "pandas", "scikit-learn")
        },
        "device": device.type,
        "torch_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }


def variant_grid(
    config: dict,
    dataset_id: str,
    embedding: str,
    source: dict | None = None,
    architecture: str | None = None,
) -> list[dict]:
    """Build equal-size explicit search grids without importing scratch tuning results."""
    spec = get_dataset(dataset_id)
    ModelVariant(
        dataset_id,
        "bilstm",
        architecture or ("text" if spec.task_type == "sentiment" else "a"),
        embedding,
    )
    settings = config["bilstm_variants"]
    base = {**settings["defaults"], **settings["datasets"][dataset_id]}
    if "pretrained_embedding" in base:
        raise ValueError("Pass pretrained metadata as the explicit source argument")
    base["architecture"] = "b" if architecture == "b" else "a"
    base["selection_metric"] = "f1_macro" if spec.language == "pl" else "accuracy"
    if embedding == "scratch":
        if source is not None:
            raise ValueError("Scratch cannot have pretrained source metadata")
    else:
        if not source or source.get("kind") != embedding or source.get("language") != spec.language:
            raise ValueError("A matching embedding source is required")
        base["pretrained_embedding"] = copy.deepcopy(source)
    axes = settings["grid"]
    allowed = {"hidden_size", "lr", "dropout", "batch_size", "num_layers"}
    if not axes or set(axes) - allowed:
        raise ValueError("Unknown or empty tuning axes; embedding dimension is fixed")
    if any(not values or len(values) != len(set(values)) for values in axes.values()):
        raise ValueError("Grid axes must be nonempty and unique")
    return [
        dict(
            base,
            **dict(zip(axes, values, strict=True)),
            epochs=settings["tuning_epochs"],
            patience=settings["tuning_patience"],
        )
        for values in itertools.product(*axes.values())
    ]


def _checked_result(
    namespace: Path, identity: ExperimentIdentity, inputs: list[Path]
) -> dict | None:
    index = namespace / "bilstm_variant_run.json"
    if not index.exists():
        return None
    manifest = json.loads(index.read_text())
    if manifest.get("status") != "completed" or manifest.get("experiment") != identity.to_dict():
        raise ValueError("Invalid completed experiment")
    run_id = manifest.get("run_id", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid saved run ID")
    directory = namespace / "runs" / run_id
    if json.loads((directory / "manifest.json").read_text()) != manifest:
        raise ValueError("Run history differs from its index")
    if fingerprint_files(inputs, PROJECT_ROOT) != manifest["inputs"]:
        raise ValueError("Run inputs changed")
    outputs = manifest["outputs"]
    if any(Path(name).is_absolute() or ".." in Path(name).parts for name in outputs):
        raise ValueError("Unsafe output path")
    if fingerprint_files([directory / name for name in outputs], directory) != outputs:
        raise ValueError("Run output hash mismatch")
    result = json.loads((directory / "result.json").read_text())
    checkpoint = project_path(result["checkpoint"])
    if (
        fingerprint_files([checkpoint], checkpoint.parent).get(checkpoint.name)
        != outputs["model.pt"]
    ):
        raise ValueError("Published checkpoint hash mismatch")
    return result


def run_variants(
    config: dict,
    dataset_id: str,
    embedding: str,
    *,
    phase: str,
    source: dict | None = None,
    device: torch.device | None = None,
    seed: int | None = None,
    resume: bool = True,
    max_new_trials: int | None = None,
    architecture: str | None = None,
) -> dict:
    """Plan, tune on train/val, or evaluate final replicas after verified selection.

    Completed trials are resumed only after checking their inputs and output bytes.
    Interrupted epochs are restarted as a new immutable run. Final test data is
    opened only after selection integrity is established and training is finished.
    """
    if phase not in {"plan", "tune", "train"}:
        raise ValueError("Unknown phase")
    device = device or torch.device("cpu")
    if device.type not in {"cpu", "cuda"} or (
        device.type == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("Requested CPU/CUDA device is unavailable")
    if max_new_trials is not None and (phase != "tune" or max_new_trials < 1):
        raise ValueError("max_new_trials is positive and only applies to tuning")
    grid = variant_grid(config, dataset_id, embedding, source, architecture)
    spec = get_dataset(dataset_id)
    variant = ModelVariant(
        dataset_id,
        "bilstm",
        architecture or ("text" if spec.task_type == "sentiment" else "a"),
        embedding,
    )
    settings = config["bilstm_variants"]
    seeds = config["experiment_protocol"]["training_seeds"]
    if (
        not seeds
        or len(seeds) != len(set(seeds))
        or any(type(value) is not int or value < 0 for value in seeds)
        or type(settings["selection_seed"]) is not int
        or settings["selection_seed"] < 0
    ):
        raise ValueError("Training seeds must be unique and nonempty")
    if seed is not None and (phase != "train" or seed not in seeds):
        raise ValueError("seed selects a declared final replica only")
    if phase == "plan":
        return {
            "variant": variant.variant_id,
            "trial_count": len(grid),
            "grid": grid,
            "selection_seed": settings["selection_seed"],
            "final_seeds": seeds,
            "architecture_b": "implemented",
            "status": "planned_not_executed",
        }
    # Canonical persisted parameters never contain the current VM root.
    for entry in grid:
        if "pretrained_embedding" in entry:
            entry["pretrained_embedding"]["path"] = relative_path(
                entry["pretrained_embedding"]["path"]
            )
    data_dir = project_path(config["paths"]["data_processed"]) / dataset_id
    splits, inputs = load_transformer_splits(data_dir, dataset_id)
    if source:
        inputs.append(project_path(source["path"]))
    context = {
        "storage_schema": 2,
        "runtime": training_runtime(device),
        "inputs": fingerprint_files(inputs, PROJECT_ROOT),
        "grid": grid,
        "settings": settings,
        "device": device.type,
        "sources": fingerprint_files([PROJECT_ROOT / name for name in SOURCES], PROJECT_ROOT),
        "versions": {
            name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandas")
        },
    }
    context_id = _digest(context)
    results = project_path(config["paths"]["results"])
    selection_path = (
        results / "bilstm_variants" / variant.variant_id / context_id / "selection.json"
    )
    protocol = config["experiment_protocol"]["id"]

    new_jobs = 0

    def job(
        hparams: dict,
        job_seed: int,
        stage: str,
        extra_inputs: list[Path],
        selection: dict | None = None,
    ) -> dict:
        nonlocal new_jobs
        identity = ExperimentIdentity(
            protocol,
            variant,
            job_seed,
            "train",
            parameters={
                "stage": stage,
                "context": context,
                "hparams": hparams,
                "selection_digest": _digest(selection) if selection else None,
            },
        )
        namespace = results / "experiments" / identity.experiment_id
        job_inputs = inputs + extra_inputs
        if resume:
            old = _checked_result(namespace, identity, job_inputs)
            if old is not None:
                return old
        run_config = {**config, "seed": job_seed}
        with ExperimentRun(
            PROJECT_ROOT, results, "bilstm_variant", run_config, job_inputs, experiment=identity
        ) as run:
            runtime_hparams = copy.deepcopy(hparams)
            if "pretrained_embedding" in runtime_hparams:
                runtime_hparams["pretrained_embedding"]["path"] = str(
                    project_path(runtime_hparams["pretrained_embedding"]["path"])
                )
            wrapper, metrics = train_bilstm(
                splits,
                mode="text" if spec.task_type == "sentiment" else "pair",
                dataset_id=dataset_id,
                label_names=spec.label_names,
                hparams=runtime_hparams,
                seed=job_seed,
                device=device,
                eval_splits=["val"],
            )
            wrapper.run_id = run.run_id
            if stage == "final":
                test, _ = load_transformer_splits(data_dir, dataset_id, ("test",))
                columns = ["text"] if spec.task_type == "sentiment" else ["premise", "hypothesis"]
                validate_split_separation({**splits, **test}, columns=columns)
                dataset = TextClassDataset(
                    test["test"], wrapper.vocab, mode=wrapper.mode, max_len=wrapper.max_len
                )
                loader = torch.utils.data.DataLoader(
                    dataset,
                    batch_size=hparams["batch_size"],
                    collate_fn=lambda items: collate_batch(items, pad_id=wrapper.vocab.pad_id),
                )
                metrics["test"] = evaluate_loader(wrapper.model, loader, device)
            checkpoint = run.directory / "model.pt"
            wrapper.save(checkpoint)
            # Verify a real round-trip without relying on the original vector file.
            loaded = BiLSTMPredictProba.load(checkpoint)
            if any(
                not torch.equal(value.cpu(), loaded.model.state_dict()[name])
                for name, value in wrapper.model.state_dict().items()
            ):
                raise ValueError("Checkpoint weights round-trip mismatch")
            if loaded.embedding_metadata != wrapper.embedding_metadata:
                raise ValueError("Checkpoint metadata round-trip mismatch")
            destination = identity.artifact_directory(
                PROJECT_ROOT / "models/experiments", run.run_id
            )
            result = {
                "run_id": run.run_id,
                "experiment": identity.to_dict(),
                "stage": stage,
                "context_id": context_id,
                "history_directory": relative_path(run.directory),
                "metrics": {name: value.as_dict() for name, value in metrics.items()},
                "hparams": hparams,
                "embedding": wrapper.embedding_metadata,
                "parameter_count": sum(p.numel() for p in wrapper.model.parameters()),
                "trainable_parameter_count": sum(
                    p.numel() for p in wrapper.model.parameters() if p.requires_grad
                ),
                "checkpoint": relative_path(destination / "model.pt"),
                "selection_split": "val",
                "selection_run_id": selection["run_id"] if selection else None,
            }
            output = run.directory / "result.json"
            _write_json(output, result)
            run.publish({output: output, checkpoint: destination / "model.pt"})
        new_jobs += 1
        return result

    if phase == "tune":
        trials = []
        for hparams in grid:
            # job() does strict resume validation; count new runs rather than attempts.
            trial = job(hparams, settings["selection_seed"], "tuning", [])
            trials.append(trial)
            # Limit is a batch boundary, not a claim about complete selection.
            if (
                max_new_trials is not None
                and new_jobs >= max_new_trials
                and len(trials) < len(grid)
            ):
                return {"complete": False, "visited_trials": len(trials), "total_trials": len(grid)}
        metric = grid[0]["selection_metric"]
        best = max(trials, key=lambda trial: trial["metrics"]["val"][metric])
        selection = {
            "context_id": context_id,
            "selection_split": "val",
            "run_id": best["run_id"],
            "best": best,
            "trials": trials,
            "tie_rule": "first_grid_entry",
            "metric": metric,
        }
        selection_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(selection_path, selection)
        return {"complete": True, "selection": str(selection_path), "best": best}
    selection = json.loads(selection_path.read_text())
    if selection.get("context_id") != context_id or selection.get("selection_split") != "val":
        raise ValueError("Selection context mismatch")
    # Regenerate all candidate identities and compare immutable verified histories.
    trials = []
    for params in grid:
        identity = ExperimentIdentity(
            protocol,
            variant,
            settings["selection_seed"],
            "train",
            parameters={
                "stage": "tuning",
                "context": context,
                "hparams": params,
                "selection_digest": None,
            },
        )
        trial = _checked_result(results / "experiments" / identity.experiment_id, identity, inputs)
        if trial is None:
            raise ValueError("Selection has incomplete tuning history")
        trials.append(trial)
    metric = grid[0]["selection_metric"]
    best = max(trials, key=lambda trial: trial["metrics"]["val"][metric])
    if (
        selection.get("trials") != trials
        or selection.get("best") != best
        or selection.get("run_id") != best["run_id"]
    ):
        raise ValueError("Selection differs from verified validation history")
    hparams = {
        **best["hparams"],
        "epochs": settings["final_epochs"],
        "patience": settings["final_patience"],
    }
    test_inputs = [data_dir / "test.parquet", selection_path]
    return {
        "complete": True,
        "replicas": [
            job(hparams, value, "final", test_inputs, selection)
            for value in ([seed] if seed is not None else seeds)
        ],
    }
