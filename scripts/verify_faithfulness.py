"""Diagnostic comp/suff checks on existing BiLSTM checkpoints, not a quality benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import load_config
from common.perturbations import perturb_input
from common.runs import ExperimentRun
from common.tasks import DATASETS
from common.words import WordSpan
from eval.faithfulness import evaluate_faithfulness
from explain.ig import explain_ig
from explain.occlusion import explain_occlusion
from explain.random_baseline import explain_random
from neural.bilstm import BiLSTMPredictProba

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Check fixed-target metrics against separate single-perturbation predictions.

    Args:
        argv: Optional diagnostic CLI arguments; no training or GPU is required.
    """
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(config["paths"]["results"]))
    args = parser.parse_args(argv)
    results = args.results_dir.resolve()
    specs = [s for s in config["app"]["models"] if s["family"] == "bilstm"]
    if len(specs) != len(DATASETS) or {s["task"] for s in specs} != set(DATASETS):
        raise ValueError("Diagnostic requires one canonical BiLSTM per dataset")
    config["paths"]["results"] = str(results)
    inputs = [ROOT / s["path"] for s in specs] + [ROOT / "configs/config.yaml"]
    with ExperimentRun(ROOT, results, "faithfulness_verification", config, inputs) as run:
        report = {
            "run_id": run.run_id,
            "scope": "diagnostic_smoke_not_quality_evaluation",
            "device": "cpu",
            "torch_version": str(torch.__version__),
            "k_percents": [0, 50, 100],
            "ranking": "signed",
            "random_seed": config["experiment_protocol"]["method_seeds"][0],
            "ig_steps": config["explain"]["ig"]["verification_steps"][0],
            "models": {},
        }
        for spec in specs:
            dataset = spec["task"]
            model = BiLSTMPredictProba.load(ROOT / spec["path"], device=torch.device("cpu"))
            raw = config["app"]["examples"][dataset][0]
            item = raw if isinstance(raw, str) else (raw["premise"], raw["hypothesis"])
            before = model.predict_proba([item])
            target = int(before[0].argmax())
            shared = {"task": dataset, "model_name": spec["id"], "target": target}
            explanations = [
                explain_random([item], model=model, seed=report["random_seed"], **shared)[0],
                explain_occlusion(model, [item], **shared)[0],
                explain_ig(model, [item], backend="own", n_steps=report["ig_steps"], **shared)[0],
            ]
            rows, maximum_error = [], 0.0
            for explanation in explanations:
                words = [
                    WordSpan(a.word, a.start, a.end, a.segment) for a in explanation.attributions
                ]
                for strategy in ("delete", "mask"):
                    records = evaluate_faithfulness(
                        model,
                        [item],
                        [explanation],
                        k_percents=report["k_percents"],
                        removal=strategy,
                        mask_token=model.vocab.UNK,
                    )
                    for record in records:
                        assert record["target_index"] == target
                        for metric in ("comprehensiveness", "sufficiency"):
                            keep_only = metric == "sufficiency"
                            selected = record["selected_indices"]
                            changed = len(selected) < len(words) if keep_only else bool(selected)
                            perturbed = (
                                perturb_input(
                                    item,
                                    selected,
                                    words=words,
                                    visible_ends=record["visible_source_ends"],
                                    removal=strategy,
                                    mask_token=model.vocab.UNK,
                                    keep_only=keep_only,
                                )
                                if changed
                                else item
                            )
                            expected = float(
                                before[0, target] - model.predict_proba([perturbed])[0, target]
                            )
                            maximum_error = max(maximum_error, abs(expected - record[metric]))
                            np.testing.assert_allclose(
                                record[metric], expected, atol=1e-6, rtol=1e-5
                            )
                    rows.extend(records)
            np.testing.assert_allclose(model.predict_proba([item]), before, atol=1e-7)
            report["models"][dataset] = {
                "model_id": spec["id"],
                "training_run_id": model.run_id,
                "example": item,
                "original_probabilities": before[0].tolist(),
                "explanations": [asdict(e) for e in explanations],
                "records": rows,
                "maximum_manual_score_error": maximum_error,
                "mask_semantics": "explicit UNK text replacement; not fixed PAD masking",
            }
            logger.info(
                "%s: %d metric records; manual difference %.3g", dataset, len(rows), maximum_error
            )
        output = run.directory / "faithfulness_verification.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        run.publish({output: results / output.name})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
