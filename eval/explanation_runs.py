"""Content-bound, resumable XAI jobs on immutable cohorts and local trained checkpoints."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import logging
import math
import platform
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from common.experiments import ExperimentIdentity, ModelVariant
from common.runs import ExperimentRun, _key, _write_json, fingerprint_files
from common.seed import set_seed
from common.tasks import get_dataset
from data_io.explain_subsets import load_explain_subsets
from data_io.transformer_splits import load_transformer_splits
from eval.cost_pilot import (
    device_peak_memory,
    process_peak_rss_bytes,
    reset_device_peak,
    select_length_pilot,
    summarize_cost,
    synchronize_device,
)
from eval.explanation_store import digest, job_lock, load_examples, save_example
from eval.faithfulness import evaluate_faithfulness
from explain.attention import explain_attention_rollout
from explain.grad_x_input import explain_grad_x_input
from explain.ig import explain_ig
from explain.lime_expl import explain_lime
from explain.occlusion import explain_occlusion
from explain.random_baseline import explain_random
from explain.shap_expl import explain_shap
from neural.bilstm import BiLSTMPredictProba
from neural.transformer import TransformerPredictProba
from neural.vocab import Vocab
from scripts.package_colab_stage3 import _history_files

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationRequest:
    """One checkpoint/method/seed/cohort job; incidental disk paths do not define identity."""

    dataset_id: str
    family: str
    checkpoint: Path
    training_manifest: Path
    cohort_directory: Path
    method: str
    method_seed: int | None = None
    cohort_split: str = "full"
    diagnostic: bool = False
    limit: int | None = None
    target: int | None = None
    k_percents: tuple[float, ...] = (1, 5, 10, 20, 50)
    removals: tuple[str, ...] = ("delete", "mask")
    ranking: str = "signed"
    mask_token: str | None = None
    batch_size: int = 32
    ig_steps: int = 50
    ig_backend: str = "captum"
    ig_score: str = "logit"
    aggregation: str = "sum"
    occlusion_mode: str = "delete"
    grad_score: str = "logit"
    lime_samples: int = 500
    lime_kernel_width: float = 25.0
    lime_ridge_alpha: float = 1.0
    lime_mode: str = "delete"
    shap_max_evals: int = 200
    shap_mode: str = "delete"
    cost_pilot: bool = False


def _validate(request, config, device):
    spec = get_dataset(request.dataset_id)
    variant = ModelVariant(
        spec.id,
        request.family,
        ("a" if request.family == "bilstm" else "pair") if spec.task_type == "nli" else "text",
        "scratch" if request.family == "bilstm" else "pretrained",
    )
    if request.family not in {"bilstm", "distilbert", "herbert"} or request.method not in {
        "ig",
        "random",
        "occlusion",
        "grad_x_input",
        "lime",
        "shap",
        "attention_rollout",
    }:
        raise ValueError("Unsupported model family or explanation method")
    if request.method in {"random", "lime", "shap"}:
        if (
            type(request.method_seed) is not int
            or request.method_seed not in config["experiment_protocol"]["method_seeds"]
        ):
            raise ValueError("Random/LIME/SHAP require an explicit protocol method seed")
    elif request.method_seed is not None:
        raise ValueError("Deterministic methods do not accept a method seed")
    if request.method == "attention_rollout":
        if request.family == "bilstm":
            raise ValueError("Rollout requires a transformer family")
        if request.aggregation not in {"sum", "mean", "max"}:
            raise ValueError("Invalid rollout aggregation")
    if request.method == "shap" and (
        type(request.shap_max_evals) is not int
        or request.shap_max_evals < 1
        or request.shap_mode not in {"delete", "mask"}
    ):
        raise ValueError("Invalid SHAP budget or masking settings")
    if request.cohort_split not in {"full", "slow"} or type(request.diagnostic) is not bool:
        raise ValueError("Invalid cohort split or scope")
    if type(request.cost_pilot) is not bool or (
        request.cost_pilot
        and (not request.diagnostic or request.limit is None or request.cohort_split != "full")
    ):
        raise ValueError("Cost pilot requires diagnostic scope, a limit and full selection")
    if request.limit is not None and (
        not request.diagnostic or type(request.limit) is not int or request.limit < 1
    ):
        raise ValueError("A positive limit requires explicit diagnostic scope")
    if request.target is not None and (
        type(request.target) is not int or request.target not in spec.label_names
    ):
        raise ValueError("Target is outside the dataset label schema")
    if (
        not request.k_percents
        or any(
            isinstance(k, bool)
            or not isinstance(k, Real)
            or not math.isfinite(k)
            or not 0 <= k <= 100
            for k in request.k_percents
        )
        or len(set(request.k_percents)) != len(request.k_percents)
    ):
        raise ValueError("Unique finite percentages in [0,100] are required")
    if (
        not request.removals
        or len(set(request.removals)) != len(request.removals)
        or not set(request.removals) <= {"delete", "mask"}
        or request.ranking not in {"signed", "absolute"}
    ):
        raise ValueError("Invalid perturbation strategies or ranking")
    if type(request.batch_size) is not int or request.batch_size < 1:
        raise ValueError("Batch size must be positive")
    if request.method == "ig" and (
        type(request.ig_steps) is not int
        or request.ig_steps < 1
        or request.ig_backend not in {"own", "captum"}
        or request.ig_score not in {"logit", "probability"}
        or request.aggregation not in {"sum", "mean", "max"}
    ):
        raise ValueError("Invalid IG settings")
    if request.occlusion_mode not in {"delete", "mask"}:
        raise ValueError("Invalid occlusion mode")
    if request.method == "grad_x_input" and (
        request.grad_score not in {"logit", "probability"}
        or request.aggregation not in {"sum", "mean", "max"}
    ):
        raise ValueError("Invalid gradient times input settings")
    if request.method == "lime":
        if (
            type(request.lime_samples) is not int
            or request.lime_samples < 2
            or request.lime_mode not in {"delete", "mask"}
        ):
            raise ValueError("Invalid LIME neighborhood settings")
        for name, value in (
            ("kernel width", request.lime_kernel_width),
            ("ridge alpha", request.lime_ridge_alpha),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value < 0
                or (name == "kernel width" and value == 0)
            ):
                raise ValueError(f"Invalid LIME {name}")
    if device.type not in {"cpu", "cuda"} or (
        device.type == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("Requested CPU/CUDA device is unavailable")
    return variant


def _checkpoint_inventory(path):
    if path.is_symlink():
        raise ValueError("Checkpoint symlinks are not accepted")
    if not path.exists():
        raise ValueError("Checkpoint is missing")
    entries = list(path.rglob("*")) if path.is_dir() else [path]
    if any(p.is_symlink() for p in entries):
        raise ValueError("Checkpoint contains symlinks")
    files = sorted(p for p in entries if p.is_file())
    if not files:
        raise ValueError("Checkpoint is empty or contains symlinks")
    base = path if path.is_dir() else path.parent
    recorded = fingerprint_files(files, base)
    if path.is_file():
        recorded = {"weights": next(iter(recorded.values()))}
    return files, recorded


def _checkpoint(request):
    path = request.checkpoint
    files, recorded = _checkpoint_inventory(path)
    checkpoint_hash = digest(recorded) if path.is_dir() else recorded["weights"]["sha256"]
    proof_bytes = request.training_manifest.read_bytes()
    proof_info = {"sha256": hashlib.sha256(proof_bytes).hexdigest(), "size": len(proof_bytes)}
    training = json.loads(proof_bytes)
    expected_kind = (
        {"bilstm_train", f"{request.dataset_id}_bilstm_train", "bilstm_variant"}
        if request.family == "bilstm"
        else {"transformer_train"}
    )
    if (
        training.get("status") != "completed"
        or training.get("kind") not in expected_kind
        or type(training.get("seed")) is not int
        or not training.get("run_id")
    ):
        raise ValueError("A completed matching training manifest is required")
    outputs = training.get("outputs", {})
    if training["kind"] == "bilstm_variant" and (
        not path.is_file() or outputs.get("model.pt") != recorded["weights"]
    ):
        raise ValueError("Variant checkpoint differs from the final model output")
    if path.is_dir():
        first = next(iter(recorded))
        prefixes = [
            key[: -len(first)]
            for key, info in outputs.items()
            if (key == first or key.endswith("/" + first)) and info == recorded[first]
        ]
        if not any(
            all(outputs.get(prefix + name) == info for name, info in recorded.items())
            for prefix in prefixes
        ):
            raise ValueError("Checkpoint files do not match one coherent training output directory")
    for name, info in recorded.items():
        candidates = [
            value
            for key, value in outputs.items()
            if name == "weights" or key == name or key.endswith("/" + name)
        ]
        if info not in candidates:
            raise ValueError(f"Checkpoint SHA-256 differs from training proof: {name}")
    return files, recorded, checkpoint_hash, training, proof_info


def _marker(request):
    needed = (
        "mask" in request.removals
        or (request.method == "occlusion" and request.occlusion_mode == "mask")
        or (request.method == "lime" and request.lime_mode == "mask")
        or (request.method == "shap" and request.shap_mode == "mask")
    )
    if not needed:
        return None
    marker = request.mask_token
    if marker is None:
        if request.family == "bilstm":
            marker = Vocab.UNK
        else:
            from transformers import AutoTokenizer

            marker = AutoTokenizer.from_pretrained(
                request.checkpoint, local_files_only=True, trust_remote_code=False
            ).mask_token
    if not isinstance(marker, str) or not marker.strip():
        raise ValueError("Mask evaluation requires an explicit or native marker")
    return marker


def _load_model(request, device):
    if request.family == "bilstm":
        return BiLSTMPredictProba.load(request.checkpoint, device=device)
    return TransformerPredictProba.load(request.checkpoint, device=device)


def _explain(model, item, *, request, marker):
    options = {
        "target": request.target,
        "model_name": f"{request.family}_{request.dataset_id}",
        "task": request.dataset_id,
    }
    if request.method == "random":
        return explain_random([item], model=model, seed=request.method_seed, **options)[0]
    if request.method == "occlusion":
        return explain_occlusion(
            model,
            [item],
            mode=request.occlusion_mode,
            mask_token=marker,
            batch_size=request.batch_size,
            **options,
        )[0]
    if request.method == "grad_x_input":
        return explain_grad_x_input(
            model, [item], score=request.grad_score, aggregation=request.aggregation, **options
        )[0]
    if request.method == "lime":
        return explain_lime(
            model,
            [item],
            seed=request.method_seed,
            num_samples=request.lime_samples,
            kernel_width=request.lime_kernel_width,
            ridge_alpha=request.lime_ridge_alpha,
            mode=request.lime_mode,
            mask_token=marker,
            batch_size=request.batch_size,
            **options,
        )[0]
    if request.method == "shap":
        return explain_shap(
            model,
            [item],
            seed=request.method_seed,
            max_evals=request.shap_max_evals,
            mode=request.shap_mode,
            mask_token=marker,
            batch_size=request.batch_size,
            **options,
        )[0]
    if request.method == "attention_rollout":
        return explain_attention_rollout(model, [item], aggregation=request.aggregation, **options)[
            0
        ]
    return explain_ig(
        model,
        [item],
        backend=request.ig_backend,
        n_steps=request.ig_steps,
        score=request.ig_score,
        aggregation=request.aggregation,
        **options,
    )[0]


def _implementation(root):
    sources = [
        p
        for folder in ("common", "data_io", "neural", "baselines", "explain", "eval", "scripts")
        for p in (root / folder).rglob("*.py")
    ]
    return fingerprint_files(sources, root)


def _method_options(request, marker):
    method = {"target": request.target}
    if request.method == "ig":
        method.update(
            backend=request.ig_backend,
            n_steps=request.ig_steps,
            score=request.ig_score,
            aggregation=request.aggregation,
            baseline="pad",
        )
    elif request.method == "occlusion":
        method.update(
            mode=request.occlusion_mode,
            mask_token=marker if request.occlusion_mode == "mask" else None,
            batch_size=request.batch_size,
        )
    elif request.method == "grad_x_input":
        method.update(
            score=request.grad_score,
            aggregation=request.aggregation,
            formula="input_times_gradient",
        )
    elif request.method == "lime":
        method.update(
            num_samples=request.lime_samples,
            kernel_width=request.lime_kernel_width,
            ridge_alpha=request.lime_ridge_alpha,
            mode=request.lime_mode,
            mask_token=marker if request.lime_mode == "mask" else None,
            batch_size=request.batch_size,
            feature_selection="none",
            distance="cosine_binary_presence_times_100",
            sampling="uniform_removed_count_without_replacement",
            regressor="Ridge/cholesky/intercept",
        )
    elif request.method == "shap":
        method.update(
            algorithm="PermutationExplainer",
            masker="Independent/single_zero_background/word_occurrences",
            link="identity",
            score="probability",
            max_evals=request.shap_max_evals,
            mode=request.shap_mode,
            mask_token=marker if request.shap_mode == "mask" else None,
            batch_size=request.batch_size,
        )
    elif request.method == "attention_rollout":
        method.update(
            class_dependent=False,
            head_fusion="mean",
            residual="add_identity_then_row_normalize",
            layer_order="bottom_to_top_left_multiply",
            source_token="CLS",
            source_index=0,
            aggregation=request.aggregation,
            content_renormalized=False,
        )
    return method


def _runtime_context(device):
    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.machine(),
        "python": platform.python_version(),
        "cuda_version": torch.version.cuda,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "numpy",
                "pandas",
                "transformers",
                "captum",
                "tokenizers",
                "lime",
                "scikit-learn",
                "scipy",
                "shap",
            )
        },
    }


def _parameters(
    root, request, checkpoint_files, training, proof_info, cohort_files, examples, marker, device
):
    method = _method_options(request, marker)
    return {
        "schema_version": 1,
        "cost_pilot": (
            {
                "source_split": "val",
                "selection": "equally_spaced_raw_word_length_ranks",
                "count": request.limit,
                "warmup": "one_prediction",
                "timing": "perf_counter_cuda_synchronized"
                if device.type == "cuda"
                else "perf_counter_cpu",
                "memory": "process_lifetime_high_water",
                "cuda_memory": "per_example_peak_including_model_and_reserved_pool"
                if device.type == "cuda"
                else None,
                "torch_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(),
            }
            if request.cost_pilot
            else None
        ),
        "checkpoint_files": checkpoint_files,
        "training_manifest_sha256": proof_info["sha256"],
        "training_run_id": training["run_id"],
        "cohort_files": fingerprint_files(cohort_files, request.cohort_directory),
        "selected_examples_sha256": digest(examples),
        "scope": "diagnostic" if request.diagnostic else request.cohort_split,
        "limit": request.limit,
        "method_options": method,
        "metrics": {
            "k_percents": list(request.k_percents),
            "removals": list(request.removals),
            "ranking": request.ranking,
            "mask_token": marker if "mask" in request.removals else None,
            "batch_size": request.batch_size,
        },
        "implementation": _implementation(root),
        "runtime": _runtime_context(device),
    }


def _completed(namespace, definition, hashes):
    canonical = namespace / "summary.json"
    commit = namespace / "explanation_evaluation_run.json"
    # Publication writes this marker last. Without it, finish from validated examples.
    if not commit.exists():
        return None
    if not canonical.exists() or not (namespace / "examples.jsonl").exists():
        raise ValueError("Published XAI artifacts are missing; integrity check failed")
    manifest = json.loads(commit.read_text())
    if manifest.get("status") != "completed" or manifest.get("experiment") != definition:
        raise ValueError("Completed XAI run identity mismatch")
    run_id = manifest["run_id"]
    if not isinstance(run_id, str) or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("Invalid XAI run path")
    directory = namespace / "runs" / run_id
    if json.loads((directory / "manifest.json").read_text()) != manifest:
        raise ValueError("XAI run manifest mismatch")
    _history_files(directory, manifest)
    summary = json.loads(canonical.read_text())
    if (
        summary != json.loads((directory / "summary.json").read_text())
        or summary["example_files"] != hashes
    ):
        raise ValueError("Completed XAI result integrity mismatch")
    if (namespace / "examples.jsonl").read_bytes() != (directory / "examples.jsonl").read_bytes():
        raise ValueError("Published XAI examples differ from history")
    return summary


def run_explanations(
    root: Path,
    results: Path,
    config: dict[str, Any],
    request: EvaluationRequest,
    *,
    device: torch.device,
    resume: bool = True,
) -> dict[str, Any]:
    """Evaluate a bound job, atomically resuming complete examples without duplicates.

    Args:
        root: Project root containing the exact implementation sources.
        results: Artifact root; jobs live in experiments/<experiment_id>.
        config: Project protocol and training seed declarations.
        request: Checkpoint/cohort/method and explicit evaluation options.
        device: Explicit CPU/CUDA device, never silently downgraded.
        resume: Reuse verified examples; False refuses an existing progress directory.

    Returns:
        Complete summary with exact scope/n, hashes and published ordered JSONL.

    Raises:
        ValueError: If provenance, context or cached example integrity is inconsistent.
        FileExistsError: If resume is disabled for an existing job.
        RuntimeError: If another process is already writing the same job.
    """
    root, results = root.resolve(), results.resolve()
    variant = _validate(request, config, device)
    checkpoint_inputs, checkpoint_files, checkpoint_hash, training, proof_info = _checkpoint(
        request
    )
    if training["kind"] == "bilstm_variant":
        experiment = training["experiment"]
        variant = ModelVariant(**experiment["variant"])
        if (
            variant.dataset_id != request.dataset_id
            or variant.family != request.family
            or experiment["variant_id"] != variant.variant_id
            or experiment["phase"] != "train"
            or experiment["training_seed"] != training["seed"]
            or experiment["parameters"]["stage"] != "final"
        ):
            raise ValueError("Expected a final BiLSTM variant for the requested dataset")
        if variant.architecture == "b" and request.method == "ig" and not request.diagnostic:
            raise ValueError("BiLSTM B research IG requires the adaptive qualification protocol")
    if training["seed"] not in config["experiment_protocol"]["training_seeds"]:
        raise ValueError("Training seed is outside the protocol")
    if request.cost_pilot:
        cohort_files = [request.cohort_directory / name for name in ("summary.json", "val.parquet")]
        cohort_before = fingerprint_files(cohort_files, request.cohort_directory)
        splits, _ = load_transformer_splits(request.cohort_directory, request.dataset_id, ("val",))
        cohort_n = len(splits["val"])
        frame = select_length_pilot(splits["val"], request.dataset_id, count=request.limit)
    else:
        cohort_files = [
            request.cohort_directory / name
            for name in ("manifest.json", "test_explain.parquet", "test_explain_slow.parquet")
        ]
        cohort_before = fingerprint_files(cohort_files, request.cohort_directory)
        full, slow, cohort_manifest = load_explain_subsets(request.cohort_directory)
        if cohort_manifest["dataset_id"] != request.dataset_id:
            raise ValueError("Cohort dataset mismatch")
        frame = full if request.cohort_split == "full" else slow
        cohort_n = len(frame)
        frame = frame.iloc[: request.limit] if request.limit is not None else frame
    spec = get_dataset(request.dataset_id)
    items = (
        frame.text.tolist()
        if spec.task_type == "sentiment"
        else list(zip(frame.premise, frame.hypothesis, strict=True))
    )
    expected = [
        {
            "example_index": i,
            "example_id": str(row.example_id),
            "input_sha256": digest(item),
            "label": int(row.label),
        }
        for i, ((_, row), item) in enumerate(zip(frame.iterrows(), items, strict=True))
    ]
    marker = _marker(request)
    parameters = _parameters(
        root,
        request,
        checkpoint_files,
        training,
        proof_info,
        cohort_files,
        expected,
        marker,
        device,
    )
    if parameters["cohort_files"] != cohort_before:
        raise ValueError("Cohort inputs changed while building experiment identity")
    cohort_hash = (
        digest(parameters["cohort_files"])
        if request.cost_pilot
        else parameters["cohort_files"]["manifest.json"]["sha256"]
    )
    cohort_id = (
        f"{request.dataset_id}/val-cost-pilot/{cohort_hash}"
        if request.cost_pilot
        else f"{request.dataset_id}/{request.cohort_split}/{cohort_hash}"
    )
    identity = ExperimentIdentity(
        config["experiment_protocol"]["id"],
        variant,
        training["seed"],
        "xai",
        request.method,
        request.method_seed,
        cohort_id,
        checkpoint_hash,
        parameters=parameters,
    )
    definition = identity.to_dict()
    namespace = results / "experiments" / identity.experiment_id
    inputs = [*checkpoint_inputs, request.training_manifest, *cohort_files]
    bound_inputs = {
        _key(path, root): checkpoint_files[
            path.relative_to(request.checkpoint).as_posix()
            if request.checkpoint.is_dir()
            else "weights"
        ]
        for path in checkpoint_inputs
    }
    bound_inputs[_key(request.training_manifest, root)] = proof_info
    bound_inputs.update({_key(path, root): cohort_before[path.name] for path in cohort_files})
    implementation = parameters["implementation"]

    def _check_bound_inputs():
        try:
            _, current_checkpoint = _checkpoint_inventory(request.checkpoint)
            if current_checkpoint != checkpoint_files:
                raise ValueError(
                    "Checkpoint input inventory changed after identity was established"
                )
            other_inputs = [request.training_manifest, *cohort_files]
            expected_other = {
                _key(path, root): bound_inputs[_key(path, root)] for path in other_inputs
            }
            if fingerprint_files(other_inputs, root) != expected_other:
                raise ValueError("Experiment inputs changed after identity was established")
            if _implementation(root) != implementation:
                raise ValueError("Implementation changed after experiment identity was established")
        except OSError as error:
            raise ValueError("Bound experiment inputs are missing or changed") from error

    with job_lock(namespace):
        _check_bound_inputs()
        progress = namespace / "progress"
        if progress.exists() and not resume:
            raise FileExistsError("Job already exists; use resume or a new results directory")
        progress.mkdir(exist_ok=True)
        state = {"schema_version": 1, "definition": definition, "expected": expected}
        state_path = progress / "state.json"
        if state_path.exists():
            if json.loads(state_path.read_text()) != state:
                raise ValueError("XAI progress state integrity mismatch")
        else:
            _write_json(state_path, state)
        completed = load_examples(progress, expected, definition)
        _write_json(
            progress / "status.json",
            {
                "experiment_id": identity.experiment_id,
                "completed_n": len(completed),
                "expected_n": len(expected),
                "complete": len(completed) == len(expected),
            },
        )
        logger.info(
            "%s/%s: reusing %d/%d examples",
            request.dataset_id,
            request.method,
            len(completed),
            len(expected),
        )
        files = sorted((progress / "examples").glob("*.json"))
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        cached = _completed(namespace, definition, hashes)
        if cached is not None:
            _check_bound_inputs()
            return cached
        settings = copy.deepcopy(config)
        settings["seed"] = training["seed"]
        with ExperimentRun(
            root, results, "explanation_evaluation", settings, inputs, experiment=identity
        ) as run:
            if run.manifest["inputs"] != bound_inputs or any(
                run.manifest["source_fingerprints"].get(name) != info
                for name, info in implementation.items()
            ):
                raise ValueError("Run inputs or implementation differ from experiment identity")
            model = None
            load_seconds = warmup_seconds = 0.0
            if len(completed) != len(expected):
                _check_bound_inputs()
                if request.cost_pilot:
                    synchronize_device(device)
                load_started = perf_counter()
                model = _load_model(request, device)
                if request.cost_pilot:
                    synchronize_device(device)
                load_seconds = perf_counter() - load_started
                if model.dataset_id != request.dataset_id or model.run_id != training["run_id"]:
                    raise ValueError("Loaded model dataset/run differs from training proof")
                if (
                    training["kind"] == "bilstm_variant"
                    and model.model.architecture != variant.architecture
                ):
                    raise ValueError("Loaded BiLSTM architecture differs from training proof")
                if request.family != "bilstm" and model.checkpoint_role != "fine_tuned":
                    raise ValueError("Prototype checkpoints cannot become own training results")
                _check_bound_inputs()
                set_seed(training["seed"])
                if request.cost_pilot:
                    synchronize_device(device)
                    warmup_started = perf_counter()
                    model.predict_proba([items[0]])
                    synchronize_device(device)
                    warmup_seconds = perf_counter() - warmup_started
            for i, (item, example) in enumerate(zip(items, expected, strict=True)):
                if i in completed:
                    continue
                if request.cost_pilot:
                    synchronize_device(device)
                    reset_device_peak(device)
                measured_started = perf_counter()
                explanation = _explain(model, item, request=request, marker=marker)
                if request.cost_pilot:
                    synchronize_device(device)
                explanation_seconds = perf_counter() - measured_started
                metrics_started = perf_counter()
                records = []
                for strategy in request.removals:
                    values = evaluate_faithfulness(
                        model,
                        [item],
                        [explanation],
                        k_percents=list(request.k_percents),
                        removal=strategy,
                        mask_token=marker,
                        ranking=request.ranking,
                        batch_size=request.batch_size,
                    )
                    for record in values:
                        record.update(
                            example_id=example["example_id"],
                            example_index=i,
                            input_sha256=example["input_sha256"],
                            experiment_id=identity.experiment_id,
                            checkpoint_sha256=checkpoint_hash,
                            cohort_id=cohort_id,
                            training_seed=training["seed"],
                            training_run_id=training["run_id"],
                        )
                    records.extend(values)
                if request.cost_pilot:
                    synchronize_device(device)
                payload = {
                    "schema_version": 1,
                    **example,
                    "experiment_id": identity.experiment_id,
                    "checkpoint_sha256": checkpoint_hash,
                    "cohort_id": cohort_id,
                    "explanation": asdict(explanation),
                    "records": records,
                }
                if request.cost_pilot:
                    payload["pilot_source_index"] = int(frame.iloc[i].pilot_source_index)
                    payload["pilot_word_count"] = int(frame.iloc[i].pilot_word_count)
                    payload["cost_measurement"] = {
                        "measurement_run_id": run.run_id,
                        "explanation_seconds": explanation_seconds,
                        "metrics_seconds": perf_counter() - metrics_started,
                        "process_peak_rss_bytes": process_peak_rss_bytes(),
                        "model_load_seconds": load_seconds,
                        "prediction_warmup_seconds": warmup_seconds,
                        **device_peak_memory(device),
                    }
                save_example(progress, payload, example, definition)
                completed[i] = payload
                if (
                    len(completed) == 1
                    or len(completed) % 10 == 0
                    or len(completed) == len(expected)
                ):
                    logger.info(
                        "%s/%s: completed %d/%d examples",
                        request.dataset_id,
                        request.method,
                        len(completed),
                        len(expected),
                    )
                _write_json(
                    progress / "status.json",
                    {
                        "experiment_id": identity.experiment_id,
                        "completed_n": len(completed),
                        "expected_n": len(expected),
                        "complete": len(completed) == len(expected),
                    },
                )
            files = sorted((progress / "examples").glob("*.json"))
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
            output = run.directory / "examples.jsonl"
            output.write_text(
                "".join(
                    json.dumps(completed[i], ensure_ascii=False, allow_nan=False) + "\n"
                    for i in range(len(expected))
                ),
                encoding="utf-8",
            )
            summary = {
                "schema_version": 1,
                "run_id": run.run_id,
                "experiment_id": identity.experiment_id,
                "checkpoint_sha256": checkpoint_hash,
                "training_run_id": training["run_id"],
                "training_seed": training["seed"],
                "method": request.method,
                "method_seed": request.method_seed,
                "cohort_id": cohort_id,
                "cohort_split": request.cohort_split,
                "scope": parameters["scope"],
                "complete": True,
                "cohort_complete": not request.diagnostic and len(expected) == cohort_n,
                "cohort_n": cohort_n,
                "evaluated_n": len(expected),
                "example_files": hashes,
                "metrics": [],
            }
            for strategy in request.removals:
                for k in request.k_percents:
                    rows = [
                        r
                        for p in completed.values()
                        for r in p["records"]
                        if r["removal"] == strategy and r["k_percent"] == k
                    ]
                    summary["metrics"].append(
                        {
                            "removal": strategy,
                            "k_percent": k,
                            "n": len(rows),
                            "comprehensiveness_mean": float(
                                np.mean([r["comprehensiveness"] for r in rows])
                            ),
                            "sufficiency_mean": float(np.mean([r["sufficiency"] for r in rows])),
                        }
                    )
            if request.cost_pilot:
                summary["purpose"] = "cost_pilot"
                summary["cost_profile"] = summarize_cost(
                    [completed[i] for i in range(len(expected))]
                )
            summary_path = run.directory / "summary.json"
            _write_json(summary_path, summary)
            _check_bound_inputs()
            run.publish(
                {output: namespace / output.name, summary_path: namespace / summary_path.name}
            )
        return summary
