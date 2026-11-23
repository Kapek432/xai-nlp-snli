"""Acceptance-matched historical versus audited logit IG H4 associations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import PROJECT_ROOT
from common.interface import Explanation, TokenAttribution
from eval.artifacts import hypothesis_mass
from eval.bootstrap import paired_mean_difference
from eval.explanation_store import digest
from eval.transformer_ig_audit import checked_record
from eval.xai_figure_data import fingerprint
from scripts.analyze_h4_lengths import match_lengths, rho, summarize
from scripts.package_transformer_ig_audit import INPUTS


def correlation_change(old: pd.DataFrame, new: pd.DataFrame, partial: bool) -> dict:
    """Bootstrap correlation changes with identical paired draws and refitted ranks."""

    def change(a, b):
        x, y = rho(a, "hypothesis_mass", partial), rho(b, "hypothesis_mass", partial)
        return None if x is None or y is None else y - x

    samples = []
    rng = np.random.default_rng(42)
    for _ in range(1000):
        ix = rng.integers(0, len(old), len(old))
        value = change(old.iloc[ix], new.iloc[ix])
        if value is not None:
            samples.append(value)
    bounds = np.quantile(samples, [0.025, 0.975]).tolist() if samples else [None, None]
    return dict(
        estimate=change(old, new), lower=bounds[0], upper=bounds[1], valid_resamples=len(samples)
    )


def analyze(source: Path) -> dict:
    """Validate audit/reference bindings and compare only accepted original seed-42 rows."""
    groups, inputs = [], {}
    for dataset, expected_n in [("snli", 234), ("cdsc_e", 218)]:
        manifests = list((source / dataset / "seed42").glob("*/completed.json"))
        if len(manifests) != 1:
            raise ValueError("Expected exactly one completed seed-42 audit")
        path = manifests[0]
        manifest = json.loads(path.read_text())
        identity = manifest["identity"]
        reference_path = PROJECT_ROOT / INPUTS / f"{dataset}.json"
        reference = json.loads(reference_path.read_text())
        if (
            not manifest["complete"]
            or not manifest["full_protocol"]
            or identity["dataset"] != dataset
            or identity["seed"] != 42
            or digest(identity) != manifest["binding"]
            or digest(reference) != identity["reference_sha256"]
        ):
            raise ValueError("Invalid completed audit binding")
        historical = reference["runs"]["42"]["examples"]
        joined = PROJECT_ROOT / "results/large/premise_attributions" / dataset
        csv = joined / "records.csv"
        original_manifest = joined / "premise_attributions_run.json"
        original = json.loads(original_manifest.read_text())
        if fingerprint(csv) != original["outputs"]["records.csv"]:
            raise ValueError("Historical swap join changed")
        rows = pd.read_csv(csv).query('method == "ig"').copy()
        if not rows.example_id.is_unique or set(rows.example_id) != set(identity["example_ids"]):
            raise ValueError("Cohort identity mismatch")
        examples, excluded = {}, []
        for entry in manifest["records"]:
            if entry["score"] != "logit":
                continue
            record_path = path.parent / entry["path"]
            record = checked_record(
                json.loads(record_path.read_text()), manifest["binding"], entry["example_id"]
            )
            inputs[str(record_path.relative_to(PROJECT_ROOT))] = fingerprint(record_path)
            identifier = record["example_id"]
            old = historical[identifier]
            row = rows.set_index("example_id").loc[identifier]
            if (
                record["score"] != "logit"
                or record["target"] != old["target_index"]
                or row.label != old["label"]
                or row.xai_target != record["target"]
                or not row.target_matches
            ):
                raise ValueError("Target, label or output scale mismatch")
            if identifier in examples or identifier in excluded:
                raise ValueError("Duplicate audit input")
            if not record["accepted"]:
                excluded.append(identifier)
                continue
            examples[identifier] = dict(
                label=old["label"],
                target_index=record["target"],
                attributions=record["explanation"]["attributions"],
            )
        if len(examples) != expected_n or set(examples) | set(excluded) != set(rows.example_id):
            raise ValueError("Unexpected acceptance coverage")
        old = match_lengths(
            rows[rows.example_id.isin(examples)].sort_values("example_id"), historical
        )
        new = match_lengths(
            old.drop(columns=["n_p", "n_h", "expected_mass", "excess_mass"]), examples
        )
        for index, row in new.iterrows():
            attrs = [TokenAttribution(**a) for a in examples[row.example_id]["attributions"]]
            new.loc[index, "hypothesis_mass"] = hypothesis_mass(
                Explanation(attrs, "ig", "", dataset)
            )
        new["excess_mass"] = new.hypothesis_mass - new.expected_mass
        if not np.array_equal(old[["n_p", "n_h"]], new[["n_p", "n_h"]]):
            raise ValueError("Visible input lengths changed")
        if old.hypothesis_mass.isna().any() or new.hypothesis_mass.isna().any():
            raise ValueError("Undefined mass on accepted paired subset")
        conditions = []
        for group, indices in [("all", old.index), *old.groupby("label").groups.items()]:
            a, b = old.loc[indices], new.loc[indices]
            conditions.append(
                dict(
                    group=str(group),
                    old=summarize(a, 1000, 42),
                    new=summarize(b, 1000, 42),
                    raw_correlation_change=correlation_change(a, b, False),
                    partial_correlation_change=correlation_change(a, b, True),
                    mass_change=paired_mean_difference(
                        dict(zip(b.example_id, b.hypothesis_mass)),
                        dict(zip(a.example_id, a.hypothesis_mass)),
                    ),
                )
            )
        for p in [path, reference_path, csv, original_manifest]:
            inputs[str(p.relative_to(PROJECT_ROOT))] = fingerprint(p)
        groups.append(
            dict(
                dataset=dataset,
                training_seed=42,
                score="logit",
                n=len(old),
                excluded_n=len(excluded),
                excluded_ids=sorted(excluded),
                accepted_class_counts={str(k): int(v) for k, v in old.label.value_counts().items()},
                excluded_class_counts={
                    str(k): int(v)
                    for k, v in rows[rows.example_id.isin(excluded)].label.value_counts().items()
                },
                conditions=conditions,
            )
        )
    return dict(
        groups=groups,
        input_fingerprints=inputs,
        bootstrap=dict(resamples=1000, seed=42, confidence=0.95),
        scope="Fixed historical premise swaps and labels; original seed42; accepted logit IG only. "
        "Historical and new IG share identical accepted IDs and visible lengths. "
        "Associations conditional on acceptance, not causal effects or full-cohort replacements.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "results/large/ig_audit_received/20261118/full",
    )
    args = parser.parse_args()
    result = analyze(args.source)
    target = PROJECT_ROOT / "results/transformer_ig_audit_h4.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(target)
