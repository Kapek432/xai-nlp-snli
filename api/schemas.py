"""Request and response bodies for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class FeatureOut(BaseModel):
    id: str
    stage: int
    status: str
    title: str
    description: str


class CapabilitiesOut(BaseModel):
    stages: list[dict[str, Any]]
    features: list[FeatureOut]


class ModelOut(BaseModel):
    id: str
    task: str
    family: str
    title: str
    feature: str
    stage: int
    status: str
    available: bool
    hypothesis_only: bool
    train_hint: str


class MethodOut(BaseModel):
    id: str
    title: str
    description: str
    feature: str
    stage: int
    status: str
    families: list[str]


class PredictIn(BaseModel):
    model_id: str
    text: str | None = None
    premise: str | None = None
    hypothesis: str | None = None


class ExplainIn(PredictIn):
    method: str
    top_k: int = Field(default=12, ge=1, le=100)


class PredictOut(BaseModel):
    model_id: str
    task: str
    labels: list[str]
    probabilities: list[float]
    predicted_index: int
    predicted_label: str


class AttributionOut(BaseModel):
    word: str
    importance: float
    segment: str | None
    kind: Literal["token", "feature"] = "token"
    start: int | None = None
    end: int | None = None


class ExplainOut(BaseModel):
    model_id: str
    method: str
    predicted_label: str
    attributions: list[AttributionOut]


class MetricRow(BaseModel):
    run_id: str | None = None
    model: str
    task: str
    family: str
    hypothesis_only: bool
    split: str
    accuracy: float
    f1_macro: float
    f1_weighted: float
    n: int


class FigureOut(BaseModel):
    name: str
    title: str
    url: str
