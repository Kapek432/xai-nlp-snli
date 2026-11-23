"""Compare premise-only and hypothesis-only perturbations at matched word budgets."""

from pathlib import Path

import torch

from api.settings import load_settings
from common.config import PROJECT_ROOT, load_config
from common.perturbations import perturb_input
from common.runs import _write_json, fingerprint_files
from common.words import WordSpan
from data_io.explain_subsets import load_explain_subsets
from eval.bootstrap import bootstrap_mean, paired_mean_difference
from eval.explanation_store import digest
from eval.xai_figure_data import fingerprint
from explain.perturbation_context import prepare_context
from neural.transformer import TransformerPredictProba
from scripts.evaluate_perturbation_shift import _publications
from scripts.evaluate_transformer_ig_ablations import MODELS, REMOVALS


def _compare(model, cases, job):
    records = []
    for case in cases.itertuples(index=False):
        item = (case.premise, case.hypothesis)
        published = job.examples[case.example_id]
        if (published["input_sha256"], published["label"]) != (digest(item), case.label):
            raise ValueError(f"Mismatched publication: {case.example_id}")
        context = prepare_context(model, item, published["target_index"])
        target = context.target
        original = float(context.original_probabilities[target])
        if (
            context.predicted != target
            or abs(original - published["original_target_probability"]) > 1e-4
        ):
            raise ValueError(f"Original prediction differs: {case.example_id}")
        attrs = published["attributions"]
        if [
            WordSpan(w["word"], w["start"], w["end"], w["segment"]) for w in attrs
        ] != context.words:
            raise ValueError(f"Visible word alignment differs: {case.example_id}")
        positions = {
            segment: sorted(
                (i for i, word in enumerate(context.words) if word.segment == segment),
                key=lambda i: attrs[i]["importance"],
                reverse=True,
            )
            for segment in ("premise", "hypothesis")
        }
        budget = min((len(attrs) + 4) // 5, *(len(indices) for indices in positions.values()))
        if not budget:
            continue
        variants = [
            perturb_input(
                item,
                indices[:budget],
                removal=removal,
                mask_token=model.tokenizer.mask_token,
                words=context.words,
                visible_ends=context.visible_ends,
            )
            for removal in REMOVALS
            for indices in positions.values()
        ]
        drops = original - model.predict_proba(variants)[:, target]
        for i, removal in enumerate(REMOVALS):
            records.append(
                {
                    "example_id": case.example_id,
                    "budget": budget,
                    "removal": removal,
                    "premise_drop": float(drops[i * 2]),
                    "hypothesis_drop": float(drops[i * 2 + 1]),
                }
            )
    return records


def main():
    """Run the two NLI interventions on the common test sample and save paired contrasts."""
    torch.set_num_threads(2)
    processed = Path(load_config()["paths"]["data_processed"])
    root = PROJECT_ROOT / "results"
    summary = {}
    for dataset in ("snli", "cdsc_e"):
        print(f"{dataset}: perturbacje w jednym segmencie", flush=True)
        cohort = processed / "xai/full_v1" / dataset
        _, cases, _ = load_explain_subsets(cohort)
        cohort_files = {
            name: fingerprint(cohort / name)
            for name in ("manifest.json", "test_explain.parquet", "test_explain_slow.parquet")
        }
        jobs, archive = _publications(dataset, cohort_files)
        job = jobs["ig"]
        checkpoint = load_settings().models[MODELS[dataset]].path
        weights = fingerprint_files(
            sorted(p for p in checkpoint.rglob("*") if p.is_file()), checkpoint
        )
        if digest(weights) != job.definition["checkpoint_sha256"]:
            raise ValueError(f"Unexpected checkpoint for {dataset}")
        model = TransformerPredictProba.load(checkpoint, device=torch.device("cpu"))
        records = _compare(model, cases, job)
        path = root / f"large/nli_segment_perturbation/{dataset}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(path, {"records": records})
        metrics = {}
        for removal in REMOVALS:
            groups = {
                key: {r["example_id"]: r[f"{key}_drop"] for r in records if r["removal"] == removal}
                for key in ("premise", "hypothesis")
            }
            metrics[removal] = {
                **{key: bootstrap_mean(list(values.values())) for key, values in groups.items()},
                "hypothesis_minus_premise": paired_mean_difference(
                    groups["hypothesis"], groups["premise"]
                ),
            }
        summary[dataset] = {
            "input_n": len(cases),
            "archive": archive,
            "cohort_files": cohort_files,
            "ig_job_id": job.definition["experiment_id"],
            "checkpoint_sha256": digest(weights),
            "details": fingerprint(path),
            "metrics": metrics,
        }
    _write_json(root / "nli_segment_perturbation.json", summary)


if __name__ == "__main__":
    main()
