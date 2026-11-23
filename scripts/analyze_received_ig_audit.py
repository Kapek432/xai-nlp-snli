"""Validate received numerical traces and summarize matched IG audit comparisons."""

import json
from collections import Counter

from common.config import PROJECT_ROOT
from common.perturbations import top_k_indices
from common.runs import _write_json, fingerprint_files
from eval.explanation_store import digest
from eval.transformer_ig_audit import PROTOCOL, assess_convergence, checked_record
from scripts.package_transformer_ig_audit import INPUTS

ROOT = PROJECT_ROOT / "results/large/ig_audit_received/20261118"


def main():
    """Check acceptance decisions and report descriptive leaders on identical IDs."""
    groups = []
    summary_path = PROJECT_ROOT / "results/transformer_ig_convergence_summary.json"
    summary = json.loads(summary_path.read_text())
    for path in sorted((ROOT / "full").rglob("completed.json")):
        manifest = json.loads(path.read_text())
        identity = manifest["identity"]
        if digest(identity) != manifest["binding"] or identity["protocol"] != PROTOCOL:
            raise ValueError("Invalid identity")
        ds, seed = identity["dataset"], identity["seed"]
        ref_path = PROJECT_ROOT / INPUTS / f"{ds}.json"
        reference = json.loads(ref_path.read_text())["runs"][str(seed)]
        records = {}
        steps = Counter()
        for entry in manifest["records"]:
            r = checked_record(
                json.loads((path.parent / entry["path"]).read_text()),
                manifest["binding"],
                entry["example_id"],
            )
            trace = r["trace"]
            for index, level in enumerate(trace):
                if level["steps"] != identity["steps"][index]:
                    raise ValueError("Unexpected quadrature level")
                if index:
                    prev, cur = trace[index - 1]["metadata"], level["metadata"]
                    # Assessments store vector stability; verify numerical completeness afresh.
                    a = level["assessment"]
                    complete = assess_convergence(
                        [1],
                        [1],
                        prev["convergence_delta"],
                        cur["convergence_delta"],
                        prev["output_delta"],
                        cur["output_delta"],
                        score=r["score"],
                    )["completeness_ok"]
                    accepted = complete and a["words_stable"] and all(a["top_k_stable"].values())
                    if complete != a["completeness_ok"] or accepted != a["accepted"]:
                        raise ValueError("Inconsistent numerical acceptance")
                    if index < len(trace) - 1 and accepted:
                        raise ValueError("Continued after acceptance")
            if r["accepted"] != trace[-1]["assessment"]["accepted"]:
                raise ValueError("Final acceptance differs")
            records[r["score"], r["example_id"]] = r
            steps[r["score"], trace[-1]["steps"]] += 1
        group = {"dataset": ds, "seed": seed, "runtime": identity["runtime"], "scales": {}}
        sg = next(g for g in summary["groups"] if (g["dataset"], g["seed"]) == (ds, seed))
        for scale in identity["scores"]:
            eligible = {i: r for (s, i), r in records.items() if s == scale and r["accepted"]}
            counts = Counter(reference["examples"][i]["label"] for i in eligible)
            all_counts = Counter(r["label"] for r in reference["examples"].values())
            changed = sum(
                set(top_k_indices([a["importance"] for a in r["explanation"]["attributions"]], 20))
                != set(
                    top_k_indices(
                        [a["importance"] for a in reference["examples"][i]["attributions"]], 20
                    )
                )
                for i, r in eligible.items()
            )
            leaders = []
            for removal in ("delete", "mask"):
                for metric in ("comprehensiveness", "sufficiency"):
                    values = {
                        row["comparator"]: row["old_mean"]["estimate"]
                        for row in sg["scales"][scale]["comparisons_at_20_percent"]
                        if row["removal"] == removal and row["metric"] == metric
                    }
                    row = next(
                        row
                        for row in sg["scales"][scale]["comparisons_at_20_percent"]
                        if row["removal"] == removal and row["metric"] == metric
                    )
                    values["ig_converged"] = row["new_mean"]["estimate"]
                    winner = (max if metric == "comprehensiveness" else min)(values, key=values.get)
                    leaders.append(
                        {"removal": removal, "metric": metric, "leader": winner, "means": values}
                    )
            group["scales"][scale] = {
                "accepted_n": len(eligible),
                "changed_top20_n": changed,
                "class_counts_all": dict(all_counts),
                "class_counts_accepted": dict(counts),
                "mean_visible_words_accepted": sum(
                    len(r["explanation"]["attributions"]) for r in eligible.values()
                )
                / len(eligible),
                "mean_visible_words_rejected": (
                    sum(
                        len(r["explanation"]["attributions"])
                        for (s, _), r in records.items()
                        if s == scale and not r["accepted"]
                    )
                    / (250 - len(eligible))
                    if len(eligible) < 250
                    else None
                ),
                "stopping_steps": {str(n): v for (s, n), v in steps.items() if s == scale},
                "leaders": leaders,
            }
        groups.append(group)
    total = {s: sum(g["scales"][s]["accepted_n"] for g in groups) for s in ("logit", "probability")}
    result = {
        "groups": groups,
        "accepted_totals": total,
        "conditions": 6000,
        "trace_validation": (
            "Completeness and acceptance logic rechecked; intermediate word vectors not stored."
        ),
        "inputs": fingerprint_files(
            [ROOT / "transformer_ig_audit_output_manifest.json", summary_path], PROJECT_ROOT
        ),
    }
    _write_json(PROJECT_ROOT / "results/transformer_ig_audit_analysis.json", result)
    print("Accepted totals", total)
    for scale in ("logit", "probability"):
        for metric in ("comprehensiveness", "sufficiency"):
            print(
                scale,
                metric,
                Counter(
                    r["leader"]
                    for g in groups
                    for r in g["scales"][scale]["leaders"]
                    if r["metric"] == metric
                ),
            )


if __name__ == "__main__":
    main()
