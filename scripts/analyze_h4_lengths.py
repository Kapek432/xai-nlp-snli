"""Length-controlled, associational H4 analysis of original seed-42 publications."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common.config import PROJECT_ROOT
from eval.published_jobs import load_published_job
from eval.xai_figure_data import fingerprint


def rho(frame: pd.DataFrame, column: str, partial: bool = False) -> float | None:
    """Correlate ranks, optionally residualizing ranks on both lengths and class dummies."""
    if len(frame) < 4:
        return None
    xy = np.column_stack([rankdata(frame[column]), rankdata(frame.delta_prem)])
    if partial:
        controls = np.column_stack(
            [
                np.ones(len(frame)),
                rankdata(frame.n_h),
                rankdata(frame.n_p),
                pd.get_dummies(frame.label, drop_first=True, dtype=float).to_numpy(),
            ]
        )
        if len(frame) - np.linalg.matrix_rank(controls) < 3:
            return None
        xy -= controls @ np.linalg.lstsq(controls, xy, rcond=None)[0]
    xy -= xy.mean(axis=0)
    norms = np.linalg.norm(xy, axis=0)
    if np.any(norms < 1e-10):
        return None
    return float(np.clip(xy[:, 0] @ xy[:, 1] / np.prod(norms), -1, 1))


def summarize(frame: pd.DataFrame, resamples: int, seed: int) -> dict:
    """Bootstrap paired input rows and recompute ranks and controls in every draw."""
    specs = {
        "expected_mass": lambda f: float(f.expected_mass.mean()),
        "hypothesis_mass": lambda f: float(f.hypothesis_mass.mean()),
        "excess_mass": lambda f: float(f.excess_mass.mean()),
        "raw_spearman": lambda f: rho(f, "hypothesis_mass"),
        "partial_spearman": lambda f: rho(f, "hypothesis_mass", True),
        "excess_spearman": lambda f: rho(f, "excess_mass"),
        "excess_partial_spearman": lambda f: rho(f, "excess_mass", True),
    }
    values = {name: [] for name in specs}
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        draw = frame.iloc[rng.integers(0, len(frame), len(frame))]
        for name, function in specs.items():
            value = function(draw)
            if value is not None:
                values[name].append(value)
    result = {"n": len(frame)}
    for name, function in specs.items():
        samples = values[name]
        bounds = np.quantile(samples, [0.025, 0.975]).tolist() if samples else [None, None]
        result[name] = dict(
            estimate=function(frame), lower=bounds[0], upper=bounds[1], valid_resamples=len(samples)
        )
    return result


def match_lengths(rows: pd.DataFrame, examples: dict) -> pd.DataFrame:
    """Match IDs, targets and labels; count published visible word occurrences."""
    if not rows.example_id.is_unique:
        raise ValueError("Duplicate input IDs in condition")
    output = rows.copy()
    lengths = []
    for row in rows.itertuples():
        example = examples[row.example_id]
        if example["label"] != row.label or example["target_index"] != row.xai_target:
            raise ValueError("Publication identity mismatch")
        words = example["attributions"]
        lengths.append(
            tuple(
                sum(w["kind"] == "token" and w["segment"] == segment for w in words)
                for segment in ("premise", "hypothesis")
            )
        )
    output[["n_p", "n_h"]] = lengths
    if (output.n_p + output.n_h == 0).any():
        raise ValueError("No visible words")
    output["expected_mass"] = output.n_h / (output.n_h + output.n_p)
    output["excess_mass"] = output.hypothesis_mass - output.expected_mass
    return output


def analyze(dataset: str, resamples: int = 1000) -> Path:
    """Verify original publications and save compact and detailed length controls."""
    root = PROJECT_ROOT
    base = root / "results"
    joined = base / "large/premise_attributions" / dataset
    manifest_path = joined / "premise_attributions_run.json"
    manifest = json.loads(manifest_path.read_text())
    records = joined / "records.csv"
    if (
        manifest["status"] != "completed"
        or fingerprint(records) != manifest["outputs"]["records.csv"]
    ):
        raise ValueError("Invalid original matched publication")
    inputs = {
        str(manifest_path.relative_to(root)): fingerprint(manifest_path),
        str(records.relative_to(root)): fingerprint(records),
    }
    for name, expected in manifest["inputs"].items():
        path = root / name
        if fingerprint(path) != expected:
            raise ValueError(f"Changed original input: {name}")
        inputs[name] = expected
    rows = pd.read_csv(records)
    proof = json.loads((base / f"{dataset}_xai_import_verification.json").read_text())
    restored = root / proof["restored_root"]
    archive = json.loads((restored / "xai_evaluation_output_manifest.json").read_text())
    conditions, detailed = [], []
    for job_id in archive["job_ids"]:
        namespace = restored / "results/experiments" / job_id
        definition = json.loads((namespace / "explanation_evaluation_run.json").read_text())[
            "experiment"
        ]
        if definition["training_seed"] != 42 or definition["parameters"]["cost_pilot"]:
            continue
        method, seed = definition["method"], definition["method_seed"]
        subset = rows[
            (rows.method == method)
            & (rows.method_seed.isna() if seed is None else rows.method_seed == seed)
        ]
        if subset.empty:
            continue
        job = load_published_job(namespace, include_attributions=True)
        for path, info in job.inputs.items():
            inputs[str(path.relative_to(root))] = info
        matched = match_lengths(subset, job.examples)
        detailed.append(matched)
        usable = matched[matched.target_matches & matched.hypothesis_mass.notna()]
        for group, frame in [("all", usable), *usable.groupby("label")]:
            conditions.append(
                dict(
                    method=method,
                    method_seed=seed,
                    group=str(group),
                    excluded=len(matched) - len(usable),
                    **summarize(frame, resamples, 42),
                )
            )
    detail = pd.concat(detailed, ignore_index=True)
    if len(detail) != len(rows) or detail.duplicated(["example_id", "method", "method_seed"]).any():
        raise ValueError("Incomplete or duplicated condition coverage")
    out = base / "large/h4_length_controls" / dataset
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / "records.csv", index=False)
    provenance = out / "provenance.json"
    provenance.write_text(json.dumps(inputs, indent=2) + "\n")
    summary = dict(
        dataset=dataset,
        training_seed=42,
        bootstrap=dict(resamples=resamples, seed=42),
        interpretation="Associations only; linear residualization of ranks, not causality.",
        undefined="null for constant ranks/residuals, n<4, or residual df<3; invalid draws omitted",
        length_unit="Published kind=token occurrences by segment, after model truncation",
        provenance_fingerprint=fingerprint(provenance),
        records_fingerprint=fingerprint(out / "records.csv"),
        conditions=conditions,
    )
    target = base / f"{dataset}_h4_length_controls.json"
    target.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["snli", "cdsc_e"], required=True)
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()
    print(analyze(args.dataset, args.resamples))
