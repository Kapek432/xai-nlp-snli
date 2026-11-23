"""Test whether lexical distribution shift tracks changes in faithfulness (H3)."""

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common.config import PROJECT_ROOT, load_config
from common.perturbations import perturb_input, top_k_indices
from common.runs import _write_json
from common.words import WordSpan
from data_io.explain_subsets import load_explain_subsets
from eval.bootstrap import bootstrap_mean, paired_mean_difference
from eval.explanation_store import digest
from eval.published_jobs import load_published_job
from eval.xai_figure_data import METHODS, STOCHASTIC, fingerprint
from scripts.evaluate_transformer_ig_ablations import METRICS
from scripts.export_web_faithfulness import DATASETS

TOKEN = re.compile(r"\[mask\]|<mask>|\w+|[^\w\s]")
MASK = "[mask]"
END = "<end>"
BEGIN = "<begin>"
UNKNOWN = "<unknown>"


def _tokens(text):
    return [MASK if token == "<mask>" else token for token in TOKEN.findall(text.casefold())]


class BigramModel:
    """Train a smoothed lexical language model on original training segments."""

    def __init__(self, train, columns):
        counts = Counter()
        for column in columns:
            for text in train[column]:
                counts.update(_tokens(text))
        self.vocabulary = {word for word, count in counts.items() if count > 1}
        self.vocabulary.update((MASK, UNKNOWN, END))
        self.unigrams = Counter()
        self.bigrams = Counter()
        self.contexts = Counter()
        for column in columns:
            for text in train[column]:
                tokens = self._sequence(text)
                self.unigrams.update(tokens)
                self.bigrams.update(zip([BEGIN, *tokens[:-1]], tokens, strict=True))
                self.contexts.update([BEGIN, *tokens[:-1]])
        self.denominator = sum(self.unigrams.values()) + len(self.vocabulary)

    def _sequence(self, text):
        return [
            *(token if token in self.vocabulary else UNKNOWN for token in _tokens(text)),
            END,
        ]

    def score(self, item):
        """Return mean negative log predictive probability over both segments if paired."""
        losses = []
        for text in (item,) if isinstance(item, str) else item:
            previous = BEGIN
            for word in self._sequence(text):
                prior = (self.unigrams[word] + 1) / self.denominator
                probability = (self.bigrams[previous, word] + 10 * prior) / (
                    self.contexts[previous] + 10
                )
                losses.append(-math.log(probability))
                previous = word
        return float(np.mean(losses))


def _publications(dataset, cohort_files):
    root = PROJECT_ROOT
    proof = json.loads((root / f"results/{dataset}_xai_import_verification.json").read_text())
    restored = root / proof.get("restored_root", ".")
    provenance = root / proof["provenance_directory"] if dataset == "sst2" else restored
    path = provenance / "xai_evaluation_output_manifest.json"
    archive = json.loads(path.read_text())
    if (
        not proof["status"]["complete"]
        or not archive["complete"]
        or archive["dataset_id"] != dataset
        or (dataset == "sst2" and digest(archive) != proof["output_manifest_sha256"])
    ):
        raise ValueError(f"Expected verified import for {dataset}")
    jobs = {}
    for job_id in archive["job_ids"]:
        directory = restored / "results/experiments" / job_id
        manifest = directory / "explanation_evaluation_run.json"
        definition = json.loads(manifest.read_text())["experiment"]
        method = definition["method"]
        if (
            definition["training_seed"] != 42
            or definition["parameters"]["cost_pilot"]
            or definition["method_seed"] != (101 if method in STOCHASTIC else None)
        ):
            continue
        if (
            method in jobs
            or definition["experiment_id"] != job_id
            or definition["variant"]["dataset_id"] != dataset
            or definition["parameters"]["cohort_files"] != cohort_files
        ):
            raise ValueError(f"Unexpected publication for {dataset}: {job_id}")
        for artifact in (manifest, directory / "summary.json", directory / "examples.jsonl"):
            if fingerprint(artifact) != archive["files"][artifact.relative_to(restored).as_posix()]:
                raise ValueError(f"Changed archive artifact: {artifact}")
        jobs[method] = load_published_job(directory, include_attributions=True)
    if (
        set(jobs) != set(METHODS)
        or len({j.definition["checkpoint_sha256"] for j in jobs.values()}) != 1
    ):
        raise ValueError(f"Incomplete method matrix for {dataset}")
    return jobs, fingerprint(path)


def _measure(job, cases, language_model):
    records = []
    with (job.directory / "examples.jsonl").open() as stream:
        for line in stream:
            payload = json.loads(line)
            identifier = payload["example_id"]
            if identifier not in cases:
                continue
            item, label = cases[identifier]
            example = job.examples[identifier]
            if (example["input_sha256"], example["label"]) != (digest(item), label):
                raise ValueError(f"Input differs from publication: {identifier}")
            attrs = example["attributions"]
            words = [WordSpan(w["word"], w["start"], w["end"], w["segment"]) for w in attrs]
            selected = top_k_indices([w["importance"] for w in attrs], 20)
            for row in payload["records"]:
                if row["k_percent"] != 20:
                    continue
                if selected != row["selected_indices"] or row["visible_n"] != len(words):
                    raise ValueError(f"Perturbation differs from publication: {identifier}")
                ends = row["visible_source_ends"]
                visible = (
                    item[: ends["text"]]
                    if isinstance(item, str)
                    else (item[0][: ends["premise"]], item[1][: ends["hypothesis"]])
                )
                original = language_model.score(visible)
                for metric in METRICS:
                    keep_only = metric == "sufficiency"
                    changed = len(selected) < len(words) if keep_only else bool(selected)
                    perturbed = (
                        perturb_input(
                            item,
                            selected,
                            removal=row["removal"],
                            mask_token=row["mask_token"],
                            keep_only=keep_only,
                            words=words,
                            visible_ends=ends,
                        )
                        if changed
                        else visible
                    )
                    records.append(
                        {
                            "example_id": identifier,
                            "method": job.definition["method"],
                            "metric": metric,
                            "removal": row["removal"],
                            "shift": language_model.score(perturbed) - original,
                            "probability_drop": row[metric],
                        }
                    )
    if len(records) != 4 * len(cases):
        raise ValueError("Expected both interventions and metrics for every case")
    return records


def _reversal_alignment(drops, shift_gap):
    """Measure directional concordance among methods that swap their order."""
    pairs = np.triu_indices(len(shift_gap.columns), k=1)
    delete, mask = (drops[removal].to_numpy() for removal in ("delete", "mask"))
    del_delta = delete[:, pairs[0]] - delete[:, pairs[1]]
    mask_delta = mask[:, pairs[0]] - mask[:, pairs[1]]
    shift = shift_gap.to_numpy()
    shift_delta = shift[:, pairs[0]] - shift[:, pairs[1]]
    reversals = del_delta * mask_delta < 0
    eligible = reversals & (shift_delta != 0)
    concordant = eligible & (np.sign(shift_delta) == np.sign(mask_delta))
    rates = [
        wins / count
        for wins, count in zip(concordant.sum(axis=1), eligible.sum(axis=1), strict=True)
        if count
    ]
    return {
        "reversal_count": int(reversals.sum()),
        "reversals_without_shift_direction": int((reversals & ~eligible).sum()),
        "concordance": bootstrap_mean(rates),
    }


def _summary(records, metric):
    frame = pd.DataFrame(row for row in records if row["metric"] == metric)
    shifts = frame.pivot(index="example_id", columns=["removal", "method"], values="shift")
    drops = frame.pivot(
        index="example_id", columns=["removal", "method"], values="probability_drop"
    )
    if shifts.isna().any().any() or drops.isna().any().any():
        raise ValueError("Perturbation matrix has missing values")
    delete = shifts["delete"].mean(axis=1)
    mask = shifts["mask"].mean(axis=1)
    shift_gap = shifts["mask"] - shifts["delete"]
    drop_gap = drops["mask"].abs() - drops["delete"].abs()
    # Compare methods inside each input so difficulty and length do not drive the association.
    correlations = [
        float(spearmanr(x, y).statistic)
        for x, y in zip(shift_gap.to_numpy(), drop_gap.to_numpy(), strict=True)
        if len(set(x)) > 1 and len(set(y)) > 1
    ]
    return {
        "delete_shift": bootstrap_mean(delete.tolist()),
        "mask_shift": bootstrap_mean(mask.tolist()),
        "mask_minus_delete_shift": paired_mean_difference(mask.to_dict(), delete.to_dict()),
        "within_input_spearman_shift_vs_abs_drop": bootstrap_mean(correlations),
        "undefined_input_n": len(shift_gap) - len(correlations),
        "reversal_alignment": _reversal_alignment(drops, shift_gap),
    }


def main():
    """Evaluate both intervention metrics on the shared test inputs of four datasets."""
    processed = Path(load_config()["paths"]["data_processed"])
    output = PROJECT_ROOT / "results"
    details = []
    summary = {
        "training_seed": 42,
        "stochastic_method_seed": 101,
        "k_percent": 20,
        "shift_proxy": "mean smoothed lexical bigram surprisal (nats) minus original",
        "datasets": {},
    }
    for dataset in DATASETS:
        print(f"{dataset}: fitting lexical model on train", flush=True)
        cohort = processed / "xai/full_v1" / dataset
        _, shared, _ = load_explain_subsets(cohort)
        columns = ["text"] if "text" in shared else ["premise", "hypothesis"]
        cases = {
            row.example_id: (
                row.text if len(columns) == 1 else (row.premise, row.hypothesis),
                row.label,
            )
            for row in shared.itertuples(index=False)
        }
        if len(cases) != 250:
            raise ValueError("Expected 250 distinct common inputs")
        train_path = processed / dataset / "train.parquet"
        language_model = BigramModel(pd.read_parquet(train_path, columns=columns), columns)
        cohort_files = {
            name: fingerprint(cohort / name)
            for name in ("manifest.json", "test_explain.parquet", "test_explain_slow.parquet")
        }
        jobs, archive = _publications(dataset, cohort_files)
        records = []
        for method, job in sorted(jobs.items()):
            print(f"{dataset}: {method}", flush=True)
            records.extend(_measure(job, cases, language_model))
        details.extend(dict(row, dataset=dataset) for row in records)
        summary["datasets"][dataset] = {
            "input_n": len(cases),
            "train": fingerprint(train_path),
            "cohort_files": cohort_files,
            "archive": archive,
            "job_ids": {method: job.definition["experiment_id"] for method, job in jobs.items()},
            "metrics": {metric: _summary(records, metric) for metric in METRICS},
        }
    path = output / "large/perturbation_shift/examples.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in details))
    summary["details"] = fingerprint(path)
    _write_json(output / "perturbation_shift.json", summary)


if __name__ == "__main__":
    main()
