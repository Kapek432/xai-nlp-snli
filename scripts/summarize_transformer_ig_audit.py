"""Paired, acceptance-matched comparisons for completed IG convergence audits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.config import PROJECT_ROOT
from common.runs import _write_json
from eval.bootstrap import bootstrap_mean, paired_mean_difference
from eval.transformer_ig_audit import PROTOCOL, STEPS, checked_record
from scripts.package_transformer_ig_audit import INPUTS


def summarize(root: Path, output: Path, *, allow_partial: bool = False) -> dict:
    """Compare every method on the same accepted IDs, never pool training seeds."""
    groups = []
    seen = set()
    for manifest_path in sorted(root.rglob("completed.json")):
        manifest = json.loads(manifest_path.read_text())
        if not manifest["complete"] or (not manifest["full_protocol"] and not allow_partial):
            continue
        identity = manifest["identity"]
        key = (identity["dataset"], identity["seed"])
        if key in seen:
            raise ValueError(f"Ambiguous completed audits for {key}; choose one input directory")
        seen.add(key)
        reference = json.loads((PROJECT_ROOT / INPUTS / f"{key[0]}.json").read_text())
        from eval.explanation_store import digest

        if digest(reference) != identity["reference_sha256"]:
            raise ValueError("Comparison reference changed")
        if digest(identity) != manifest["binding"]:
            raise ValueError("Completion identity checksum mismatch")
        full = (
            identity["protocol"] == PROTOCOL
            and identity["steps"] == list(STEPS)
            and identity["limit"] is None
            and set(identity["scores"]) == {"logit", "probability"}
            and len(identity["example_ids"]) == 250
            and set(identity["example_ids"]) == set(reference["runs"][str(key[1])]["examples"])
        )
        if manifest["full_protocol"] != full:
            raise ValueError("Completion scope differs from reference and numerical protocol")
        records = {}
        for entry in manifest["records"]:
            record = checked_record(
                json.loads((manifest_path.parent / entry["path"]).read_text()),
                manifest["binding"],
                entry["example_id"],
            )
            record_key = (record["score"], record["example_id"])
            if record_key in records or record["score"] != entry["score"]:
                raise ValueError("Duplicate or mismatched audit record")
            records[record_key] = record
        expected = {(s, i) for s in identity["scores"] for i in identity["example_ids"]}
        if set(records) != expected:
            raise ValueError("Completed audit has incomplete record coverage")
        job_ref = reference["runs"][str(key[1])]["jobs"]
        group = {
            "dataset": key[0],
            "seed": key[1],
            "binding": manifest["binding"],
            "full_protocol": manifest["full_protocol"],
            "scales": {},
        }
        for score in identity["scores"]:
            eligible = {i: r for (s, i), r in records.items() if s == score and r["accepted"]}
            rejected = [i for (s, i), r in records.items() if s == score and not r["accepted"]]
            comparisons = []
            for removal in ("delete", "mask"):
                for metric in ("comprehensiveness", "sufficiency"):
                    new = {
                        i: next(
                            v[metric]
                            for v in r["metrics"]
                            if v["removal"] == removal and v["k_percent"] == 20
                        )
                        for i, r in eligible.items()
                    }
                    if len(new) < 2:
                        continue
                    for method, job in job_ref.items():
                        old = next(
                            row["values"]
                            for row in job["scores"]
                            if (row["removal"], row["k_percent"], row["metric"])
                            == (removal, 20, metric)
                        )
                        paired = {i: old[i] for i in new}
                        comparisons.append(
                            {
                                "removal": removal,
                                "metric": metric,
                                "comparator": method,
                                "new_mean": bootstrap_mean(list(new.values())),
                                "old_mean": bootstrap_mean(list(paired.values())),
                                "new_minus_comparator": paired_mean_difference(new, paired),
                            }
                        )
            group["scales"][score] = {
                "accepted_n": len(eligible),
                "rejected_ids": rejected,
                "comparisons_at_20_percent": comparisons,
            }
        shared = {
            i
            for s, i in records
            if s == "logit"
            and records[s, i]["accepted"]
            and ("probability", i) in records
            and records["probability", i]["accepted"]
        }
        contrasts = []
        if len(shared) >= 2:
            for removal in ("delete", "mask"):
                for metric in ("comprehensiveness", "sufficiency"):
                    values = {
                        s: {
                            i: next(
                                r[metric]
                                for r in records[s, i]["metrics"]
                                if r["removal"] == removal and r["k_percent"] == 20
                            )
                            for i in shared
                        }
                        for s in ("logit", "probability")
                    }
                    contrasts.append(
                        {
                            "removal": removal,
                            "metric": metric,
                            "probability_minus_logit": paired_mean_difference(
                                values["probability"], values["logit"]
                            ),
                        }
                    )
        group["shared_scale_n"] = len(shared)
        group["scale_contrasts"] = contrasts
        replay_errors = []
        for (_, i), record in records.items():
            for row in record["historical_replay"]:
                for metric in ("comprehensiveness", "sufficiency"):
                    published = next(
                        v["values"][i]
                        for v in job_ref["ig"]["scores"]
                        if (v["removal"], v["k_percent"], v["metric"])
                        == (row["removal"], row["k_percent"], metric)
                    )
                    replay_errors.append(abs(row[metric] - published))
        group["max_historical_ig_metric_replay_error"] = max(replay_errors, default=0)
        group["historical_comparison_valid"] = (
            group["max_historical_ig_metric_replay_error"] <= 0.001
        )
        groups.append(group)
    expected_matrix = {(d, s) for d in ("sst2", "snli", "polemo2", "cdsc_e") for s in (42, 43, 44)}
    complete = (
        seen == expected_matrix
        and all(g["full_protocol"] for g in groups)
        and all(g["historical_comparison_valid"] for g in groups)
    )
    if not complete and not allow_partial:
        raise ValueError("Full 12-checkpoint matrix and valid historical replay required")
    result = {
        "complete": complete,
        "scope": "full" if complete else "partial_or_smoke",
        "interpretation": "Conditional pointwise paired intervals on accepted common IDs; "
        "numerical exclusions may be systematic; no multiplicity correction.",
        "groups": groups,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    result = summarize(args.root, args.output, allow_partial=args.allow_partial)
    print(json.dumps({"complete": result["complete"], "groups": len(result["groups"])}))
