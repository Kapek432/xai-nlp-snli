"""Dataset identities independent of model names and input shape."""

from dataclasses import dataclass
from typing import Literal

TaskType = Literal["sentiment", "nli"]
Language = Literal["en", "pl"]


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    title: str
    task_type: TaskType
    language: Language
    labels: tuple[str, ...]
    source: str
    has_rationales: bool = False

    @property
    def label_names(self) -> dict[int, str]:
        return dict(enumerate(self.labels))


NLI_LABELS = ("entailment", "neutral", "contradiction")
DATASETS = {
    spec.id: spec
    for spec in (
        DatasetSpec("sst2", "SST-2", "sentiment", "en", ("negative", "positive"), "nyu-mll/glue"),
        DatasetSpec(
            "snli",
            "SNLI / e-SNLI",
            "nli",
            "en",
            NLI_LABELS,
            "stanfordnlp/snli",
            has_rationales=True,
        ),
        DatasetSpec(
            "polemo2",
            "PolEmo2.0-IN",
            "sentiment",
            "pl",
            ("negative", "positive", "neutral", "ambiguous"),
            "allegro/klej-polemo2-in",
        ),
        DatasetSpec("cdsc_e", "CDSC-E", "nli", "pl", NLI_LABELS, "allegro/klej-cdsc-e"),
    )
}


def get_dataset(dataset_id: str) -> DatasetSpec:
    try:
        return DATASETS[dataset_id]
    except KeyError as error:
        raise ValueError(f"Unknown dataset: {dataset_id!r}") from error
