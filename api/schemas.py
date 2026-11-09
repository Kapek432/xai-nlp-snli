"""Request and response bodies for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from common.tasks import Language, TaskType

RemovalStrategy = Literal["delete", "mask"]


class DatasetOut(BaseModel):
    """Expose dataset identity, source and ordered class labels."""

    id: str
    title: str
    task_type: TaskType
    language: Language
    labels: list[str]
    source: str
    has_rationales: bool


class DatasetMetadata(BaseModel):
    """Identify the dataset, language and task associated with a result."""

    dataset_id: str
    task_type: TaskType
    language: Language


class FeatureOut(BaseModel):
    """Expose the availability and project stage of a feature."""

    id: str
    stage: int
    status: str
    title: str
    description: str


class CapabilitiesOut(BaseModel):
    """List project stages and their feature flags."""

    stages: list[dict[str, Any]]
    features: list[FeatureOut]


class ModelOut(DatasetMetadata):
    """Expose a model specification and checkpoint availability."""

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
    """Expose an explanation method and its supported model families."""

    id: str
    title: str
    description: str
    feature: str
    stage: int
    status: str
    families: list[str]


class PredictIn(BaseModel):
    """Specify a model and a sentence or premise/hypothesis pair."""

    model_id: str
    text: str | None = None
    premise: str | None = None
    hypothesis: str | None = None


class ExplainIn(PredictIn):
    """Request an explanation method and a bounded number of contributions."""

    method: str
    top_k: int = Field(default=12, ge=1, le=100)


class CompareIn(PredictIn):
    """Compare a bounded set of unique methods on one original prediction."""

    methods: list[str] = Field(min_length=1, max_length=8)
    include_faithfulness: bool = True
    removal: RemovalStrategy = "delete"


class InputCoverageOut(BaseModel):
    """Report how many input tokens survive model truncation."""

    total_tokens: int
    retained_tokens: int
    truncated: bool


class PredictOut(DatasetMetadata):
    """Return class probabilities, the predicted label and input coverage."""

    model_id: str
    run_id: str | None = None
    task: str
    labels: list[str]
    probabilities: list[float]
    predicted_index: int
    predicted_label: str
    input_coverage: InputCoverageOut | None = None


class WordCoverageOut(BaseModel):
    """Report word-based coverage for models without a neural tokenizer."""

    total_words: int
    retained_words: int
    truncated: bool


class AttributionOut(BaseModel):
    """Represent a signed token or feature contribution in the HTTP API."""

    word: str
    importance: float
    segment: str | None
    kind: Literal["token", "feature"] = "token"
    start: int | None = None
    end: int | None = None


class ExplainOut(BaseModel):
    """Return the predicted label and its local attribution records."""

    model_id: str
    run_id: str | None = None
    method: str
    predicted_label: str
    target_index: int | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    input_coverage: InputCoverageOut | WordCoverageOut | None = None
    attributions: list[AttributionOut]


class FaithfulnessPointOut(BaseModel):
    """Keep per-k single-example measurements and their exact removal protocol."""

    k_percent: float
    selected_n: int
    visible_n: int
    comprehensiveness: float
    sufficiency: float
    target_index: int
    removal: str
    ranking: str


class ComparisonMethodOut(BaseModel):
    """Report one method, including partial failures without fabricated results."""

    method: str
    explanation: ExplainOut | None = None
    explanation_seconds: float = 0
    error: str | None = None
    faithfulness: list[FaithfulnessPointOut] = Field(default_factory=list)
    faithfulness_error: str | None = None


class CompareOut(BaseModel):
    """Bind every compared method to the same input and model prediction."""

    prediction: PredictOut
    input: PredictIn
    include_faithfulness: bool
    removal: RemovalStrategy = "delete"
    methods: list[ComparisonMethodOut]


class MetricRow(DatasetMetadata):
    """Represent one model/split result with optional run provenance."""

    run_id: str | None = None
    seed: int | None = None
    model: str
    display_name: str | None = None
    task: str
    family: str
    hypothesis_only: bool
    split: str
    accuracy: float
    f1_macro: float
    f1_weighted: float
    n: int


class FigureOut(BaseModel):
    """Describe a published figure and its dataset/language scope."""

    name: str
    title: str
    url: str
    language: Language = "en"
    stage: int = 2
    dataset_ids: list[str] = Field(default_factory=list)
