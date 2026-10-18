"""Typed view of the ``app`` section of ``configs/config.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from common.config import PROJECT_ROOT, load_config
from common.tasks import DatasetSpec, get_dataset

FeatureStatus = Literal["live", "locked"]


@dataclass(frozen=True)
class Feature:
    id: str
    stage: int
    status: FeatureStatus
    title: str
    description: str


@dataclass(frozen=True)
class ModelSpec:
    id: str
    task: str
    family: str
    feature: str
    title: str
    path: Path | None
    train_hint: str
    hypothesis_only: bool = False

    @property
    def dataset(self) -> DatasetSpec:
        # `task` remains the dataset ID for compatibility with existing config/checkpoints.
        return get_dataset(self.task)


@dataclass(frozen=True)
class MethodSpec:
    id: str
    feature: str
    families: tuple[str, ...]


@dataclass(frozen=True)
class AppSettings:
    """Feature flags, model registry and static content for the web app."""

    stages: list[dict[str, Any]]
    features: dict[str, Feature]
    models: dict[str, ModelSpec]
    methods: dict[str, MethodSpec]
    examples: dict[str, list[Any]]
    figures: list[dict[str, str]]
    results_dir: Path

    def is_live(self, feature_id: str) -> bool:
        feature = self.features.get(feature_id)
        return feature is not None and feature.status == "live"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> AppSettings:
        """Build settings from a loaded project config.

        Args:
            config: Output of ``common.config.load_config``.

        Raises:
            ValueError: If a model or method references an unknown feature.
        """
        app = config["app"]
        features = {
            item["id"]: Feature(
                id=item["id"],
                stage=int(item["stage"]),
                status=item["status"],
                title=item["title"],
                description=item["description"],
            )
            for item in app["features"]
        }
        models = {item["id"]: _model_spec(item) for item in app["models"]}
        for model in models.values():
            dataset = model.dataset
            if model.hypothesis_only and dataset.task_type != "nli":
                raise ValueError("hypothesis_only is only supported for NLI datasets")
        methods = {
            item["id"]: MethodSpec(
                id=item["id"], feature=item["feature"], families=tuple(item["families"])
            )
            for item in app["methods"]
        }
        referenced = [spec.feature for spec in models.values()]
        referenced += [spec.feature for spec in methods.values()]
        unknown = sorted(set(referenced) - set(features))
        if unknown:
            raise ValueError(f"Unknown feature ids in app config: {unknown}")
        return cls(
            stages=list(app["stages"]),
            features=features,
            models=models,
            methods=methods,
            examples=dict(app.get("examples", {})),
            figures=list(app.get("figures", [])),
            results_dir=Path(config["paths"]["results"]),
        )


def _model_spec(item: dict[str, Any]) -> ModelSpec:
    raw_path = item.get("path")
    path: Path | None = None
    if raw_path:
        path = Path(raw_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    return ModelSpec(
        id=item["id"],
        task=item["task"],
        family=item["family"],
        feature=item["feature"],
        title=item["title"],
        path=path,
        train_hint=item.get("train_hint", ""),
        hypothesis_only=bool(item.get("hypothesis_only", False)),
    )


def load_settings() -> AppSettings:
    return AppSettings.from_config(load_config())
