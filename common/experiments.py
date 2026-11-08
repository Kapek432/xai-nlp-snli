"""Model variants and content-addressed experiment identities, separate from execution IDs."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from dataclasses import InitVar, asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from common.tasks import DATASETS, get_dataset


def _safe_name(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value) is not None


@dataclass(frozen=True)
class ModelVariant:
    """A dataset-specific model definition independent of its training seed or run."""

    dataset_id: str
    family: str
    architecture: str
    embedding: str

    def __post_init__(self) -> None:
        spec = get_dataset(self.dataset_id)
        pair = spec.task_type == "nli"
        architectures = {"text"} if not pair else {"pair"}
        embeddings = {"pretrained"}
        if self.family == "tfidf":
            architectures = {"pair", "hypothesis"} if pair else {"text"}
            embeddings = {"none"}
        elif self.family == "bilstm":
            architectures = {"a", "b"} if pair else {"text"}
            embeddings = {"scratch", "fasttext"} | ({"glove"} if spec.language == "en" else set())
        elif self.family != ("distilbert" if spec.language == "en" else "herbert"):
            raise ValueError("Model family does not match the dataset language")
        if self.architecture not in architectures or self.embedding not in embeddings:
            raise ValueError("Inapplicable model architecture or embedding")

    @property
    def variant_id(self) -> str:
        """Return a path-safe identifier preserving every variant axis."""
        return "--".join((self.dataset_id, self.family, self.architecture, self.embedding))


@dataclass(frozen=True)
class ExperimentIdentity:
    """Immutable definition of a training or checkpoint-bound explanation experiment.

    An execution still receives its own ExperimentRun.run_id. Identical definitions
    have the same experiment_id, while retries retain separate immutable run histories.
    """

    protocol_id: str
    variant: ModelVariant
    training_seed: int
    phase: str
    method: str | None = None
    method_seed: int | None = None
    cohort_id: str | None = None
    checkpoint_sha256: str | None = None
    parameters: InitVar[dict[str, Any] | None] = None
    _parameters_json: str = field(init=False, repr=False)

    def __post_init__(self, parameters: dict[str, Any] | None) -> None:
        if (
            not _safe_name(self.protocol_id)
            or type(self.training_seed) is not int
            or self.training_seed < 0
        ):
            raise ValueError("Invalid protocol ID or training seed")
        if self.phase not in {"train", "xai", "ablation"}:
            raise ValueError("Unknown experiment phase")
        if self.method_seed is not None and (
            type(self.method_seed) is not int or self.method_seed < 0
        ):
            raise ValueError("Invalid method seed")
        if self.phase == "train":
            if any(
                v is not None
                for v in (self.method, self.method_seed, self.cohort_id, self.checkpoint_sha256)
            ):
                raise ValueError("Training identities cannot contain explanation context")
        else:
            if not self.method or not _safe_name(self.method) or not self.cohort_id:
                raise ValueError("XAI identities require a method and cohort")
            cohort = PurePosixPath(self.cohort_id)
            if cohort.is_absolute() or ".." in cohort.parts or "\\" in self.cohort_id:
                raise ValueError("Invalid cohort ID")
            if not isinstance(self.checkpoint_sha256, str) or not re.fullmatch(
                r"[0-9a-f]{64}", self.checkpoint_sha256
            ):
                raise ValueError("XAI identities require the exact checkpoint SHA-256")
        try:
            normalized = json.dumps(
                parameters or {}, sort_keys=True, allow_nan=False, separators=(",", ":")
            )
        except (TypeError, ValueError) as error:
            raise ValueError("Experiment parameters must be finite JSON values") from error
        object.__setattr__(self, "_parameters_json", normalized)

    def _definition(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "variant": asdict(self.variant),
            "variant_id": self.variant.variant_id,
            "training_seed": self.training_seed,
            "phase": self.phase,
            "method": self.method,
            "method_seed": self.method_seed,
            "cohort_id": self.cohort_id,
            "checkpoint_sha256": self.checkpoint_sha256,
            "parameters": json.loads(self._parameters_json),
        }

    @property
    def experiment_id(self) -> str:
        """Return a deterministic hash of the complete experiment definition."""
        payload = json.dumps(self._definition(), sort_keys=True, separators=(",", ":"))
        return f"{self.protocol_id}--{self.phase}--{hashlib.sha256(payload.encode()).hexdigest()}"

    def to_dict(self) -> dict[str, Any]:
        """Return an independent JSON-ready definition and its stable identifier."""
        return {"experiment_id": self.experiment_id, **self._definition()}

    def artifact_directory(self, base: Path, run_id: str) -> Path:
        """Return a variant/seed/definition/run namespace without creating files.

        Args:
            base: Artifact root such as models/experiments.
            run_id: Execution identifier from ExperimentRun.

        Returns:
            Directory distinguishing variants, seeds, parameter changes and retries.

        Raises:
            ValueError: If run_id is not a safe path component.
        """
        if not _safe_name(run_id):
            raise ValueError("Unsafe run ID")
        return (
            base
            / self.protocol_id
            / self.variant.variant_id
            / f"seed-{self.training_seed}"
            / self.experiment_id
            / run_id
        )


def model_variants(config: dict[str, Any]) -> list[ModelVariant]:
    """Expand the complete EN/PL family, embedding and NLI A/B matrix.

    Args:
        config: Project configuration with experiment_protocol axes.

    Returns:
        Applicable model variants, without implying their implementation or availability.
    """
    protocol = config["experiment_protocol"]
    variants = []
    for dataset, spec in DATASETS.items():
        pair = spec.task_type == "nli"
        variants.append(ModelVariant(dataset, "tfidf", "pair" if pair else "text", "none"))
        if pair:
            variants.append(ModelVariant(dataset, "tfidf", "hypothesis", "none"))
        for architecture, embedding in itertools.product(
            protocol["nli_architectures"] if pair else ["text"],
            protocol["embeddings"][spec.language],
        ):
            variants.append(ModelVariant(dataset, "bilstm", architecture, embedding))
        variants.append(
            ModelVariant(
                dataset,
                "distilbert" if spec.language == "en" else "herbert",
                "pair" if pair else "text",
                "pretrained",
            )
        )
    if len({v.variant_id for v in variants}) != len(variants):
        raise ValueError("Duplicate variant axes in the protocol")
    return variants


def training_jobs(config: dict[str, Any]) -> list[ExperimentIdentity]:
    """Enumerate planned training definitions for every variant and independent seed.

    Args:
        config: Project configuration containing protocol ID and training seeds.

    Returns:
        Planned identities; actual runs and validation-selected parameters are separate.

    Raises:
        ValueError: If the seed list is empty or contains repetitions.
    """
    protocol = config["experiment_protocol"]
    seeds = protocol["training_seeds"]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Training seeds must be nonempty and unique")
    return [
        ExperimentIdentity(protocol["id"], variant, seed, "train")
        for variant in model_variants(config)
        for seed in seeds
    ]


def ablation_grid(config: dict[str, Any], *, require_frozen: bool = False) -> list[dict[str, Any]]:
    """Expand candidate IG axes, keeping validation freeze separate from declaration.

    Args:
        config: Configuration containing the four required IG ablation axes.
        require_frozen: Reject a draft grid when preparing a final evaluation.

    Returns:
        Full Cartesian product of the declared candidates, not measured results.

    Raises:
        ValueError: If a required axis is missing or a validated freeze is required.
    """
    definition = config["experiment_protocol"]["ablations"]
    evidence = definition.get("validation_evidence", {})
    if require_frozen and (
        definition.get("status") != "frozen"
        or evidence.get("selection_split") != "val"
        or not evidence.get("run_id")
        or not re.fullmatch(r"[0-9a-f]{64}", evidence.get("sha256", ""))
    ):
        raise ValueError("A frozen grid requires validation evidence before final evaluation")
    axes = ("aggregation", "baseline", "score", "n_steps")
    if any(
        not definition.get(axis) or len(definition[axis]) != len(set(definition[axis]))
        for axis in axes
    ):
        raise ValueError("All four ablation axes must be nonempty and unique")
    return [
        dict(zip(axes, values, strict=True))
        for values in itertools.product(*(definition[axis] for axis in axes))
    ]
