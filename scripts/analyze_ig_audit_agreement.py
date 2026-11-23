"""Acceptance-matched H2 and e-SNLI follow-ups for audited logit IG."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch
from scipy.stats import spearmanr

from common.config import PROJECT_ROOT, load_config
from common.perturbations import top_k_indices
from common.runs import fingerprint_files
from eval.bootstrap import bootstrap_mean, paired_mean_difference
from eval.explanation_store import digest
from eval.transformer_ig_audit import checked_record
from eval.xai_figure_data import fingerprint
from neural.transformer import TransformerPredictProba
from scripts.evaluate_attention_agreement import ATTR_FIELDS, _project, _sources
from scripts.evaluate_esnli_agreement import _eligible_positions, _metrics
from scripts.package_transformer_ig_audit import INPUTS

SOURCE = PROJECT_ROOT / "results/large/ig_audit_received/20261118/full"


def audited(dataset, seed):
    """Load checksum-bound logit records and their immutable original references."""
    paths = list((SOURCE / dataset / f"seed{seed}").glob("*/completed.json"))
    if len(paths) != 1:
        raise ValueError("Expected one completed audit")
    path = paths[0]
    manifest = json.loads(path.read_text())
    refpath = PROJECT_ROOT / INPUTS / f"{dataset}.json"
    reference = json.loads(refpath.read_text())
    if (
        not manifest["complete"]
        or not manifest["full_protocol"]
        or digest(manifest["identity"]) != manifest["binding"]
        or digest(reference) != manifest["identity"]["reference_sha256"]
    ):
        raise ValueError("Invalid audit reference")
    records, files = {}, {str(p.relative_to(PROJECT_ROOT)): fingerprint(p) for p in [path, refpath]}
    for entry in manifest["records"]:
        if entry["score"] != "logit":
            continue
        p = path.parent / entry["path"]
        r = checked_record(json.loads(p.read_text()), manifest["binding"], entry["example_id"])
        if r["score"] != "logit" or r["example_id"] in records:
            raise ValueError("Invalid scale or duplicated input")
        records[r["example_id"]] = r
        files[str(p.relative_to(PROJECT_ROOT))] = fingerprint(p)
    if set(records) != set(manifest["identity"]["example_ids"]):
        raise ValueError("Incomplete audit cohort")
    return records, reference["runs"][str(seed)], files


def agreement(ig, attention):
    """Return rank correlation and signed top-20-percent intersection over union."""
    top_ig, top_att = set(top_k_indices(ig, 20)), set(top_k_indices(attention, 20))
    return dict(
        jaccard=len(top_ig & top_att) / len(top_ig | top_att),
        spearman=float(spearmanr(ig, attention).statistic)
        if len(set(ig)) > 1 and len(set(attention)) > 1
        else None,
    )


def paired_summary(rows, left, right):
    """Use the identical defined input intersection for both means and paired CI."""
    usable = [r for r in rows if r[left] is not None and r[right] is not None]
    a, b = ({r["example_id"]: r[k] for r in usable} for k in [left, right])
    return dict(
        n=len(usable),
        excluded_undefined_ids=[r["example_id"] for r in rows if r not in usable],
        left_mean=bootstrap_mean(list(a.values())),
        right_mean=bootstrap_mean(list(b.values())),
        left_minus_right=paired_mean_difference(a, b),
    )


def h2():
    """Recompute cheap raw attention forwards, preserving saved rollout and checkpoints."""
    from data_io.explain_subsets import load_explain_subsets

    config = load_config()
    registry = {m["id"]: PROJECT_ROOT / m["path"] for m in config["app"]["models"]}
    torch.set_num_threads(4)
    runs, inputs, details = [], {}, []
    for dataset in ["sst2", "snli"]:
        cohort = Path(config["paths"]["data_processed"]) / "xai/full_v1" / dataset
        _, shared, _ = load_explain_subsets(cohort)
        cohort_files = {
            name: fingerprint(cohort / name)
            for name in ["manifest.json", "test_explain.parquet", "test_explain_slow.parquet"]
        }
        jobs, _ = _sources(dataset, cohort_files)
        for job in jobs.values():
            inputs.update(
                {str(p.relative_to(PROJECT_ROOT)): info for p, info in job.inputs.items()}
            )
        cases = {r.example_id: r for r in shared.itertuples(index=False)}
        for seed in [42, 43, 44]:
            audit, ref, files = audited(dataset, seed)
            inputs.update(files)
            accepted = sorted(i for i, r in audit.items() if r["accepted"])
            checkpoint = registry[f"distilbert_{dataset}" + (f"_seed{seed}" if seed != 42 else "")]
            weights = fingerprint_files(
                sorted(p for p in checkpoint.rglob("*") if p.is_file()), checkpoint
            )
            if digest(weights) != jobs[seed, "ig"].definition["checkpoint_sha256"]:
                raise ValueError("Checkpoint differs")
            model = TransformerPredictProba.load(checkpoint, device=torch.device("cpu"))
            start = time.monotonic()
            records = []
            for offset in range(0, len(accepted), 16):
                ids = accepted[offset : offset + 16]
                items = [
                    cases[i].text if dataset == "sst2" else (cases[i].premise, cases[i].hypothesis)
                    for i in ids
                ]
                batch = model.encode_for_attribution(items)
                attention = model.get_attentions(items)[-1][:, :, 0, :].double().mean(dim=1)
                for pos, (identifier, item) in enumerate(zip(ids, items, strict=True)):
                    old = jobs[seed, "ig"].examples[identifier]
                    roll = jobs[seed, "attention_rollout"].examples[identifier]
                    new = audit[identifier]
                    raw = [asdict(w) for w in _project(batch, pos, attention[pos])]
                    attrs = [
                        old["attributions"],
                        new["explanation"]["attributions"],
                        roll["attributions"],
                        raw,
                    ]
                    layouts = [[tuple(w[k] for k in ATTR_FIELDS) for w in a] for a in attrs]
                    if any(x != layouts[0] for x in layouts[1:]) or old["input_sha256"] != digest(
                        item
                    ):
                        raise ValueError("Input/word alignment differs")
                    if (
                        new["target"] != old["target_index"]
                        or roll["target_index"] != new["target"]
                    ):
                        raise ValueError("Target differs")
                    row = dict(example_id=identifier)
                    for version, source in [("old", attrs[0]), ("new", attrs[1])]:
                        values = [w["importance"] for w in source]
                        for rank in ["signed", "absolute"]:
                            ig = list(map(abs, values)) if rank == "absolute" else values
                            for name, att in [("raw", attrs[3]), ("rollout", attrs[2])]:
                                for metric, value in agreement(
                                    ig, [w["importance"] for w in att]
                                ).items():
                                    row[f"{version}_{rank}_{name}_{metric}"] = value
                    records.append(row)
            elapsed = time.monotonic() - start
            del model
            contrasts = {}
            for rank in ["signed", "absolute"]:
                for metric in ["spearman", "jaccard"]:
                    for version in ["old", "new"]:
                        contrasts[f"{version}_{rank}_{metric}_rollout_minus_raw"] = paired_summary(
                            records,
                            f"{version}_{rank}_rollout_{metric}",
                            f"{version}_{rank}_raw_{metric}",
                        )
                    for att in ["raw", "rollout"]:
                        contrasts[f"{rank}_{att}_{metric}_new_minus_old"] = paired_summary(
                            records, f"new_{rank}_{att}_{metric}", f"old_{rank}_{att}_{metric}"
                        )
            runs.append(
                dict(
                    dataset=dataset,
                    training_seed=seed,
                    n=len(accepted),
                    excluded_n=len(audit) - len(accepted),
                    class_counts={
                        str(label): sum(cases[i].label == label for i in accepted)
                        for label in sorted(set(cases[i].label for i in accepted))
                    },
                    excluded_ids=sorted(set(audit) - set(accepted)),
                    cpu_seconds=elapsed,
                    checkpoint_sha256=digest(weights),
                    contrasts=contrasts,
                )
            )
            details.extend(dict(r, dataset=dataset, training_seed=seed) for r in records)
            print(dataset, seed, len(accepted), f"{elapsed:.1f}s", flush=True)
    out = PROJECT_ROOT / "results/large/ig_audit_h2"
    out.mkdir(parents=True, exist_ok=True)
    p = out / "records.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in details))
    return dict(
        runs=runs,
        input_fingerprints=inputs,
        detail_fingerprint=fingerprint(p),
        scope="Accepted logit IG; signed/absolute top20 and ranks; CPU raw attention forwards",
    )


def esnli():
    """Use fixed historical human highlights and all 13 methods on the valid intersection."""
    path = PROJECT_ROOT / "results/large/esnli_agreement/report.json"
    original = json.loads(path.read_text())
    audit, reference, inputs = audited("snli", 42)
    inputs[str(path.relative_to(PROJECT_ROOT))] = fingerprint(path)
    accepted = {i for i, r in audit.items() if r["accepted"]}
    historical = {e["example_id"]: e for e in original["examples"]}
    valid = sorted(accepted & historical.keys())
    records = []
    for identifier in valid:
        example, record = historical[identifier], audit[identifier]
        words = [SimpleNamespace(**w) for w in example["words"]]
        attrs = record["explanation"]["attributions"]
        layout = [(w.segment, w.start, w.end, w.text) for w in words]
        if layout != [tuple(w[k] for k in ATTR_FIELDS) for w in attrs]:
            raise ValueError("eSNLI word alignment differs")
        if record["target"] != reference["examples"][identifier]["target_index"]:
            raise ValueError("eSNLI target differs")
        if (
            digest((example["premise"], example["hypothesis"]))
            != reference["examples"][identifier]["input_sha256"]
        ):
            raise ValueError("eSNLI input differs")
        eligible = _eligible_positions((example["premise"], example["hypothesis"]), words)
        selected = {
            eligible[i] for i in top_k_indices([attrs[i]["importance"] for i in eligible], 20)
        }
        methods = example["methods"] + [
            dict(method="new_ig", method_seed=None, selected=sorted(selected))
        ]
        for method in methods:
            for segment in ["pair", "premise", "hypothesis"]:
                scope = {
                    i for i, w in enumerate(words) if segment == "pair" or w.segment == segment
                }
                records.append(
                    dict(
                        example_id=identifier,
                        label=example["label"],
                        segment=segment,
                        method=method["method"],
                        method_seed=method["method_seed"],
                        **_metrics(set(method["selected"]) & scope, set(example["human"]) & scope),
                    )
                )
    conditions, contrasts = [], []
    keys = sorted({(r["method"], r["method_seed"]) for r in records}, key=str)
    for segment in ["pair", "premise", "hypothesis"]:
        for method, seed in keys:
            subset = [
                r
                for r in records
                if (r["segment"], r["method"], r["method_seed"]) == (segment, method, seed)
            ]
            conditions.append(
                dict(
                    segment=segment,
                    method=method,
                    method_seed=seed,
                    metrics={
                        k: bootstrap_mean([r[k] for r in subset if r[k] is not None])
                        for k in ["precision", "recall", "iou"]
                    },
                )
            )
            if method == "new_ig":
                continue
            new = {
                r["example_id"]: r["iou"]
                for r in records
                if r["segment"] == segment and r["method"] == "new_ig"
            }
            rows = [
                dict(example_id=r["example_id"], new=new[r["example_id"]], old=r["iou"])
                for r in subset
            ]
            contrasts.append(
                dict(
                    segment=segment,
                    comparator=method,
                    method_seed=seed,
                    **paired_summary(rows, "new", "old"),
                )
            )
    out = PROJECT_ROOT / "results/large/ig_audit_esnli"
    out.mkdir(parents=True, exist_ok=True)
    p = out / "records.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in records))
    return dict(
        training_seed=42,
        n=len(valid),
        historical_eligible_n=len(historical),
        excluded_new_ig_ids=sorted(set(audit) - accepted),
        excluded_historical_eligibility_ids=sorted(accepted - historical.keys()),
        class_counts={
            label: sum(historical[i]["label"] == label for i in valid)
            for label in sorted({e["label"] for e in historical.values()})
        },
        conditions=conditions,
        contrasts=contrasts,
        input_fingerprints=inputs,
        detail_fingerprint=fingerprint(p),
        original_annotation_source=original["source"],
        scope="Seed42; fixed valid historical highlights; accepted logit IG intersection",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["h2", "esnli"], required=True)
    args = parser.parse_args()
    result = h2() if args.task == "h2" else esnli()
    provenance = PROJECT_ROOT / f"results/large/ig_audit_{args.task}/provenance.json"
    provenance.write_text(json.dumps(result.pop("input_fingerprints"), indent=2) + "\n")
    result["provenance_path"] = str(provenance.relative_to(PROJECT_ROOT))
    result["provenance_fingerprint"] = fingerprint(provenance)
    p = PROJECT_ROOT / f"results/transformer_ig_audit_{args.task}.json"
    p.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(p)
