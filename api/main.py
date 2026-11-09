"""HTTP API for the web app.

Run from the project root:

    uv run uvicorn api.main:app --reload
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from api.comparison import compare_model, explanation_response
from api.explainers import explain_interactive
from api.registry import ModelRegistry, ModelUnavailableError
from api.schemas import (
    CapabilitiesOut,
    CompareIn,
    CompareOut,
    DatasetOut,
    ExplainIn,
    ExplainOut,
    FeatureOut,
    FigureOut,
    MethodOut,
    MetricRow,
    ModelOut,
    PredictIn,
    PredictOut,
)
from api.settings import AppSettings, ModelSpec, load_settings
from common.interface import Explanation, PredictProbaModel
from common.tasks import DATASETS, get_dataset

logger = logging.getLogger(__name__)

ModelInput = str | tuple[str, str]
Explainer = Callable[[PredictProbaModel, ModelInput, int], Explanation]

METRIC_FILES = (
    "en_majority_metrics.csv",
    "baseline_metrics.csv",
    "bilstm_metrics.csv",
    "polemo2_baseline_metrics.csv",
    "cdsc_e_baseline_metrics.csv",
    "polemo2_bilstm_metrics.csv",
    "cdsc_e_bilstm_metrics.csv",
    "stage3_final_model_metrics.csv",
)


def _explain_linear(model: PredictProbaModel, item: ModelInput, top_k: int) -> Explanation:
    return model.explain_linear(item, top_k=top_k)  # type: ignore[attr-defined]


def _interactive(model, item, top_k, *, method):
    explanation = explain_interactive(model, item, method)
    explanation.attributions = sorted(
        explanation.attributions, key=lambda a: abs(a.importance), reverse=True
    )[:top_k]
    return explanation


EXPLAINERS: dict[str, Explainer] = {
    "linear_weights": _explain_linear,
    **{
        method: partial(_interactive, method=method)
        for method in (
            "ig",
            "grad_x_input",
            "occlusion",
            "random",
            "lime",
            "shap",
            "attention_rollout",
        )
    },
}


def _locked(feature_id: str, settings: AppSettings) -> HTTPException:
    feature = settings.features[feature_id]
    return HTTPException(
        status_code=409,
        detail={
            "message": f"'{feature.title}' będzie dostępne w Etapie {feature.stage}.",
            "feature": feature.id,
            "stage": feature.stage,
        },
    )


def _model_input(spec: ModelSpec, body: PredictIn) -> ModelInput:
    if spec.dataset.task_type == "sentiment":
        if not body.text or not body.text.strip():
            raise HTTPException(status_code=422, detail="Podaj zdanie (pole 'text').")
        return body.text
    if not body.hypothesis or not body.hypothesis.strip():
        raise HTTPException(status_code=422, detail="Podaj hipotezę (pole 'hypothesis').")
    premise = body.premise or ""
    if not spec.hypothesis_only and not premise.strip():
        raise HTTPException(status_code=422, detail="Podaj przesłankę (pole 'premise').")
    return (premise, body.hypothesis)


def _label_names(model: PredictProbaModel, n_classes: int) -> list[str]:
    names: dict[int, str] = getattr(model, "label_names", {}) or {}
    return [str(names.get(index, index)) for index in range(n_classes)]


def _parse_metric_row(row: dict[str, str]) -> MetricRow:
    name = row["model"]
    dataset_id = row.get("dataset_id") or row.get("task") or name.split("_", 1)[0]
    dataset = get_dataset(dataset_id)
    for field in ("language", "task_type"):
        if row.get(field) and row[field] != getattr(dataset, field):
            raise ValueError(f"Conflicting {field} for dataset {dataset_id}")
    family = row.get("family")
    if not family:
        if "bilstm" in name:
            family = "bilstm"
        elif "tfidf" in name:
            family = "tfidf"
        else:
            raise ValueError(f"Metric row needs an explicit family: {name}")
    raw_hypothesis = row.get("hypothesis_only", "").lower()
    if raw_hypothesis not in {"", "true", "false", "1", "0"}:
        raise ValueError(f"Invalid hypothesis_only: {raw_hypothesis}")
    return MetricRow(
        run_id=row.get("run_id") or None,
        seed=int(row["seed"]) if row.get("seed") else None,
        model=name,
        display_name=row.get("display_name") or None,
        task=dataset.id,
        dataset_id=dataset.id,
        task_type=dataset.task_type,
        language=dataset.language,
        family=family,
        hypothesis_only=(
            raw_hypothesis in {"true", "1"} if raw_hypothesis else "hypothesis_only" in name
        ),
        split=row["split"],
        accuracy=float(row["accuracy"]),
        f1_macro=float(row["f1_macro"]),
        f1_weighted=float(row["f1_weighted"]),
        n=int(row["n"]),
    )


def read_metrics(results_dir: Path) -> list[MetricRow]:
    """Read available training and analysis metric files.

    Args:
        results_dir: Directory containing configured CSV metric reports.

    Returns:
        Validated metric rows; missing report files are skipped.
    """
    rows: list[MetricRow] = []
    for filename in METRIC_FILES:
        path = results_dir / filename
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            rows.extend(_parse_metric_row(row) for row in csv.DictReader(handle))
    return rows


def create_app(settings: AppSettings, registry: ModelRegistry) -> FastAPI:
    """Build the HTTP application with injected settings and model registry.

    Args:
        settings: Feature flags, model catalog and static application content.
        registry: Model registry used by prediction and explanation endpoints.

    Returns:
        Configured FastAPI application.
    """
    app = FastAPI(title="XAI NLP API")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def resolve_spec(model_id: str) -> ModelSpec:
        spec = settings.models.get(model_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Nieznany model '{model_id}'.")
        if not settings.is_live(spec.feature):
            raise _locked(spec.feature, settings)
        return spec

    def load_model(spec: ModelSpec) -> PredictProbaModel:
        try:
            return registry.get(spec.id)
        except ModelUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/capabilities")
    def capabilities() -> CapabilitiesOut:
        return CapabilitiesOut(
            stages=settings.stages,
            features=[FeatureOut(**vars(item)) for item in settings.features.values()],
        )

    @app.get("/api/models")
    def models() -> list[ModelOut]:
        out: list[ModelOut] = []
        for spec in settings.models.values():
            feature = settings.features[spec.feature]
            out.append(
                ModelOut(
                    id=spec.id,
                    task=spec.task,
                    dataset_id=spec.dataset.id,
                    task_type=spec.dataset.task_type,
                    language=spec.dataset.language,
                    family=spec.family,
                    title=spec.title,
                    feature=spec.feature,
                    stage=feature.stage,
                    status=feature.status,
                    available=registry.is_available(spec.id),
                    hypothesis_only=spec.hypothesis_only,
                    train_hint=spec.train_hint,
                )
            )
        return out

    @app.get("/api/datasets")
    def datasets() -> list[DatasetOut]:
        return [DatasetOut(**vars(spec)) for spec in DATASETS.values()]

    @app.get("/api/methods")
    def methods() -> list[MethodOut]:
        out: list[MethodOut] = []
        for spec in settings.methods.values():
            feature = settings.features[spec.feature]
            out.append(
                MethodOut(
                    id=spec.id,
                    title=feature.title,
                    description=feature.description,
                    feature=spec.feature,
                    stage=feature.stage,
                    status=feature.status,
                    families=list(spec.families),
                )
            )
        return out

    @app.get("/api/examples")
    def examples() -> dict[str, list[object]]:
        return settings.examples

    @app.post("/api/predict")
    def predict(body: PredictIn) -> PredictOut:
        spec = resolve_spec(body.model_id)
        item = _model_input(spec, body)
        model = load_model(spec)
        with registry.operation_lock(spec.id):
            probs = model.predict_proba([item])[0]  # type: ignore[list-item]
            coverage = model.input_coverage([item])[0] if hasattr(model, "input_coverage") else None
        predicted = int(probs.argmax())
        labels = _label_names(model, len(probs))
        return PredictOut(
            model_id=spec.id,
            run_id=getattr(model, "run_id", None),
            task=spec.task,
            dataset_id=spec.dataset.id,
            task_type=spec.dataset.task_type,
            language=spec.dataset.language,
            labels=labels,
            probabilities=[float(value) for value in probs],
            predicted_index=predicted,
            predicted_label=labels[predicted],
            input_coverage=coverage,
        )

    @app.post("/api/explain")
    def explain(body: ExplainIn) -> ExplainOut:
        method = settings.methods.get(body.method)
        if method is None:
            raise HTTPException(status_code=404, detail=f"Nieznana metoda '{body.method}'.")
        spec = settings.models.get(body.model_id)
        if spec is not None and spec.family not in method.families:
            raise HTTPException(
                status_code=400,
                detail=f"Metoda '{body.method}' nie dotyczy modeli typu '{spec.family}'.",
            )
        if not settings.is_live(method.feature):
            raise _locked(method.feature, settings)
        spec = resolve_spec(body.model_id)
        explainer = EXPLAINERS.get(method.id)
        if explainer is None:
            raise HTTPException(status_code=501, detail=f"Metoda '{method.id}' nie ma backendu.")
        item = _model_input(spec, body)
        model = load_model(spec)
        try:
            with registry.operation_lock(spec.id):
                explanation = explainer(model, item, body.top_k)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return explanation_response(spec, model, explanation, method=body.method)

    @app.post("/api/compare")
    def compare(body: CompareIn) -> CompareOut:
        if not settings.is_live("method_comparison"):
            raise _locked("method_comparison", settings)
        if body.include_faithfulness and not settings.is_live("faithfulness_preview"):
            raise _locked("faithfulness_preview", settings)
        if len(set(body.methods)) != len(body.methods):
            raise HTTPException(status_code=400, detail="Wybierz każdą metodę tylko raz.")
        spec = resolve_spec(body.model_id)
        if body.include_faithfulness and body.removal == "mask" and spec.family == "tfidf":
            raise HTTPException(status_code=400, detail="Dla TF-IDF dostępne jest usuwanie słów.")
        for name in body.methods:
            method = settings.methods.get(name)
            if method is None:
                raise HTTPException(status_code=404, detail=f"Nieznana metoda '{name}'.")
            if spec.family not in method.families:
                raise HTTPException(
                    status_code=400, detail=f"Metoda '{name}' nie obsługuje tego modelu."
                )
            if not settings.is_live(method.feature):
                raise _locked(method.feature, settings)
            if name not in EXPLAINERS:
                raise HTTPException(status_code=501, detail=f"Metoda '{name}' nie ma backendu.")
        item = _model_input(spec, body)
        model = load_model(spec)
        with registry.operation_lock(spec.id):
            return compare_model(model, spec, item, body)

    @app.get("/api/metrics")
    def metrics() -> list[MetricRow]:
        return read_metrics(settings.results_dir)

    figure_titles = {item["name"]: item["title"] for item in settings.figures}
    figures_dir = settings.results_dir / "figures"

    @app.get("/api/figures")
    def figures() -> list[FigureOut]:
        return [
            FigureOut(**item, url=f"/api/figures/{item['name']}")
            for item in settings.figures
            if (figures_dir / item["name"]).exists()
        ]

    @app.get("/api/figures/{name}")
    def figure(name: str) -> FileResponse:
        # Only configured names are served, so arbitrary paths cannot be requested.
        path = figures_dir / name
        if name not in figure_titles or not path.exists():
            raise HTTPException(status_code=404, detail="Brak wykresu.")
        return FileResponse(path)

    return app


def _build_default_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = load_settings()
    return create_app(settings, ModelRegistry(settings.models))


app = _build_default_app()
