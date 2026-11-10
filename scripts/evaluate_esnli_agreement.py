"""Compare saved DistilBERT attributions with human highlights on e-SNLI."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from datasets import Dataset

from common.config import PROJECT_ROOT, load_config
from common.perturbations import input_words, top_k_indices
from common.runs import _write_json
from common.tasks import NLI_LABELS
from data_io.explain_subsets import load_explain_subsets
from eval.bootstrap import bootstrap_mean
from eval.explanation_store import digest
from eval.published_jobs import load_published_job
from eval.xai_figure_data import METHODS, STOCHASTIC, fingerprint

SEGMENTS = ("premise", "hypothesis")
TRAINING_SEED = 42
K_PERCENT = 20
REPORT_EXAMPLES = (
    "snli:test:8896:a5c545580eca62b4",
    "snli:test:7286:476606ca7aa68487",
)
EXAMPLE_METHODS = (("lime", 101), ("shap", 101), ("ig", None), ("attention_rollout", None))


def _eligible_positions(item, words):
    """Exclude periods attached to the end of a whitespace-delimited word."""
    sentences = dict(zip(SEGMENTS, item, strict=True))
    return [
        i
        for i, word in enumerate(words)
        if not (
            word.text == "."
            and word.start > 0
            and sentences[word.segment][word.start - 1].isalnum()
            and (
                word.end == len(sentences[word.segment])
                or sentences[word.segment][word.end].isspace()
            )
        )
    ]


def _human_positions(annotation, item, words):
    """Project half-open e-SNLI token spans onto original word occurrences."""
    evidence = {}
    for segment, sentence in zip(SEGMENTS, item, strict=True):
        tokens = list(re.finditer(r"\S+", sentence))
        if [token.group() for token in tokens] != annotation[segment]:
            raise ValueError("Annotation token order differs from the source text")
        intervals = []
        for start, end in annotation[f"{segment}_evidence_span"]:
            if not 0 <= start < end <= len(tokens):
                raise ValueError("Annotation span is out of bounds")
            intervals.append((tokens[start].start(), tokens[end - 1].end()))
        evidence[segment] = intervals
    return {
        i
        for i, word in enumerate(words)
        if any(word.start < end and start < word.end for start, end in evidence[word.segment])
    }


def _jobs(root, proof):
    """Bind the research jobs to the verified import and published artifacts."""
    restored = root / proof["restored_root"]
    manifest = restored / "xai_evaluation_output_manifest.json"
    archive = json.loads(manifest.read_text())
    if (
        not proof["status"]["complete"]
        or not archive["complete"]
        or archive["dataset_id"] != "snli"
    ):
        raise ValueError("Expected a complete verified SNLI import")
    jobs = {}
    for job_id in archive["job_ids"]:
        directory = restored / "results/experiments" / job_id
        path = directory / "explanation_evaluation_run.json"
        definition = json.loads(path.read_text())["experiment"]
        if definition["parameters"]["cost_pilot"] or definition["training_seed"] != TRAINING_SEED:
            continue
        key = (definition["method"], definition["method_seed"])
        if key in jobs or definition["experiment_id"] != job_id:
            raise ValueError("Unexpected research job identity")
        for file in (path, directory / "summary.json", directory / "examples.jsonl"):
            if fingerprint(file) != archive["files"][file.relative_to(restored).as_posix()]:
                raise ValueError("Published job differs from the archive inventory")
        jobs[key] = load_published_job(directory, include_attributions=True)
    if set(jobs) != {
        (method, seed)
        for method in METHODS
        for seed in ((101, 102, 103) if method in STOCHASTIC else (None,))
    }:
        raise ValueError("Incomplete research matrix")
    return jobs, fingerprint(manifest)


def _metrics(selected, human):
    matches = len(selected & human)
    return {
        "precision": matches / len(selected) if selected else None,
        "recall": matches / len(human) if human else None,
        "iou": matches / len(selected | human) if selected or human else None,
    }


def _summary(values):
    if len(values) >= 2:
        return bootstrap_mean(values)
    return {"estimate": fmean(values) if values else None, "n": len(values)}


def evaluate(source: Path) -> dict:
    """Return coverage, per-pair overlap and conditional intervals for all methods."""
    source_info = fingerprint(source)
    annotations = defaultdict(list)
    source_rows = Dataset.from_file(str(source))
    for row in source_rows:
        key = tuple(tuple(row[segment]) for segment in SEGMENTS)
        annotations[key].append(row)

    root = PROJECT_ROOT
    cohort = Path(load_config()["paths"]["data_processed"]) / "xai/full_v1/snli"
    _, cases, _ = load_explain_subsets(cohort)
    proof_path = root / "results/snli_xai_import_verification.json"
    proof = json.loads(proof_path.read_text())
    if len(cases) != proof["common_n"]:
        raise ValueError("Common cohort differs from the verified import")
    jobs, archive_info = _jobs(root, proof)
    cohort_files = {
        name: fingerprint(cohort / name)
        for name in ("manifest.json", "test_explain.parquet", "test_explain_slow.parquet")
    }
    if len({job.definition["checkpoint_sha256"] for job in jobs.values()}) != 1 or any(
        job.definition["variant"]["dataset_id"] != "snli"
        or job.definition["parameters"]["cohort_files"] != cohort_files
        for job in jobs.values()
    ):
        raise ValueError("Publications differ in checkpoint or source cohort")
    exclusions = Counter()
    records = []
    examples = {}
    for case in cases.itertuples(index=False):
        item = (case.premise, case.hypothesis)
        candidates = annotations.get(tuple(tuple(sentence.split()) for sentence in item), [])
        if len(candidates) != 1:
            exclusions["missing_annotation" if not candidates else "ambiguous_annotation"] += 1
            continue
        annotation = candidates[0]
        if annotation["classification"] != NLI_LABELS[case.label]:
            exclusions["annotation_label_differs"] += 1
            continue

        words = input_words(item)
        eligible = _eligible_positions(item, words)
        human = _human_positions(annotation, item, words).intersection(eligible)
        if not human:
            exclusions["no_highlights"] += 1
            continue
        targets, layouts, scores = set(), set(), {}
        for key, job in jobs.items():
            example = job.examples[case.example_id]
            if (example["label"], example["input_sha256"]) != (case.label, digest(item)):
                raise ValueError(f"Published input or label differs for {case.example_id}")
            targets.add(example["target_index"])
            attrs = example["attributions"]
            layouts.add(tuple((w["segment"], w["start"], w["end"], w["word"]) for w in attrs))
            scores[key] = [w["importance"] for w in attrs]
        if len(targets) != 1 or len(layouts) != 1:
            raise ValueError(
                f"Methods disagree on target or word occurrences for {case.example_id}"
            )
        if targets != {case.label}:
            exclusions["prediction_label_differs"] += 1
            continue
        if layouts != {tuple((w.segment, w.start, w.end, w.text) for w in words)}:
            exclusions["incomplete_word_coverage"] += 1
            continue
        example = None
        if case.example_id in REPORT_EXAMPLES:
            example = dict(
                example_id=case.example_id,
                label=NLI_LABELS[case.label],
                premise=item[0],
                hypothesis=item[1],
                words=[asdict(word) for word in words],
                human=sorted(human),
                methods=[],
            )
            examples[case.example_id] = example
        for (method, seed), values in scores.items():
            ranked = top_k_indices([values[i] for i in eligible], K_PERCENT, ranking="signed")
            selected = {eligible[i] for i in ranked}
            if example is not None and (method, seed) in EXAMPLE_METHODS:
                example["methods"].append(
                    dict(
                        method=method,
                        method_seed=seed,
                        selected=sorted(selected),
                        iou=_metrics(selected, human)["iou"],
                    )
                )
            for segment in ("pair", *SEGMENTS):
                scope = {i for i, word in enumerate(words) if segment in ("pair", word.segment)}
                records.append(
                    dict(
                        example_id=case.example_id,
                        doc_id=annotation["doc_id"],
                        label=NLI_LABELS[case.label],
                        method=method,
                        method_seed=seed,
                        segment=segment,
                        **_metrics(selected & scope, human & scope),
                    )
                )

    if not records:
        raise ValueError("No eligible e-SNLI pairs in the common SNLI cohort")
    summary = []
    for method, seed in jobs:
        for segment in ("pair", *SEGMENTS):
            scoped = [
                row
                for row in records
                if (row["method"], row["method_seed"], row["segment"]) == (method, seed, segment)
            ]
            for label in ("all", *NLI_LABELS):
                rows = [row for row in scoped if label == "all" or row["label"] == label]
                summary.append(
                    dict(
                        method=method,
                        method_seed=seed,
                        segment=segment,
                        label=label,
                        pair_n=len(rows),
                        **{
                            key: _summary([row[key] for row in rows if row[key] is not None])
                            for key in ("precision", "recall", "iou")
                        },
                    )
                )
    return dict(
        source=dict(dataset="niurl/eraser_esnli", split="test", file=source.name, **source_info),
        provenance=dict(
            cohort=cohort_files,
            xai_import=fingerprint(proof_path),
            xai_archive=archive_info,
            jobs=[job.definition["experiment_id"] for job in jobs.values()],
        ),
        training_seed=TRAINING_SEED,
        k_percent=K_PERCENT,
        position_policy="exclude_attached_word_final_periods",
        cohort_n=len(cases),
        eligible_n=len(cases) - sum(exclusions.values()),
        exclusions=dict(exclusions),
        summary=summary,
        records=records,
        examples=[examples[key] for key in REPORT_EXAMPLES if key in examples],
    )


def main() -> None:
    """Run the offline analysis against the local ERASER e-SNLI test Arrow file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--web-output", type=Path, help="Export the summary and report examples")
    args = parser.parse_args()
    result = evaluate(args.annotations)
    if args.web_output and len(result["examples"]) != len(REPORT_EXAMPLES):
        raise ValueError("The web export requires both verified report examples")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.output, result)
    if args.web_output:
        args.web_output.parent.mkdir(parents=True, exist_ok=True)
        _write_json(
            args.web_output, {key: value for key, value in result.items() if key != "records"}
        )
    print(f"Eligible pairs: {result['eligible_n']}/{result['cohort_n']}; {result['exclusions']}")


if __name__ == "__main__":
    main()
