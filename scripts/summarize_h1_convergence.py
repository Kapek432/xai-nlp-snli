"""Summarize converged H1 conditions on matched accepted IDs with exclusions."""

import argparse
import json
from pathlib import Path

from common.config import PROJECT_ROOT
from common.perturbations import top_k_indices
from common.runs import _write_json
from eval.bootstrap import paired_mean_difference
from eval.explanation_store import digest
from eval.h1_convergence import CONDITIONS, paired_conditions
from eval.transformer_ig_audit import PROTOCOL, STEPS, assess_convergence, checked_record
from scripts.package_h1_convergence import INPUT_DIR


def metric(records, ids, removal, measure, field="metrics"):
    """Extract one fixed metric at 20 percent for each explicitly matched ID."""
    return {
        i: next(
            r[measure]
            for r in records[i][field]
            if r["removal"] == removal and r["k_percent"] == 20
        )
        for i in ids
    }


def summarize(root, output, allow_partial=False):
    """Keep conditions paired and never present unfinished matrices as complete."""
    groups = []
    seen = set()
    for path in sorted(root.rglob("completed.json")):
        completed = json.loads(path.read_text())
        identity = completed["identity"]
        ds = identity["dataset"]
        if ds in seen:
            raise ValueError("Multiple contexts for a dataset; choose an unambiguous root")
        seen.add(ds)
        reference = json.loads((PROJECT_ROOT / INPUT_DIR / f"{ds}.json").read_text())
        if (
            digest(identity) != completed["binding"]
            or digest(reference) != identity["reference_sha256"]
            or identity["protocol"] != PROTOCOL
            or identity["conditions"] != CONDITIONS
        ):
            raise ValueError("Identity/reference/protocol changed")
        full = identity["limit"] is None and identity["max_steps"] == 2048
        if completed["full_protocol"] != full or not completed["complete"]:
            raise ValueError("Completion scope differs")
        records = {name: {} for name in CONDITIONS}
        for entry in completed["records"]:
            r = checked_record(
                json.loads((path.parent / entry["file"]).read_text()),
                completed["binding"],
                entry["example_id"],
            )
            if r["condition"] != entry["condition"] or r["example_id"] in records[r["condition"]]:
                raise ValueError("Duplicated or mismatched record")
            ladder = [n for n in STEPS if n <= identity["max_steps"]]
            if (
                len(r["trace"]) < 2
                or len(r["trace"]) > len(ladder)
                or r["settings"] != CONDITIONS[r["condition"]]
            ):
                raise ValueError("Invalid condition or trace length")
            if not r["accepted"] and len(r["trace"]) != len(ladder):
                raise ValueError("Rejected record did not exhaust step budget")
            if r["explanation"]["metadata"] != r["trace"][-1]["metadata"]:
                raise ValueError("Final explanation metadata mismatch")
            if [a["importance"] for a in r["explanation"]["attributions"]] != r["trace"][-1][
                "word_scores"
            ]:
                raise ValueError("Final explanation vector mismatch")
            for index, level in enumerate(r["trace"]):
                if level["steps"] != ladder[index] or level["metadata"]["n_steps"] != ladder[index]:
                    raise ValueError("Quadrature ladder mismatch")
                if index:
                    previous = r["trace"][index - 1]
                    check = assess_convergence(
                        previous["word_scores"],
                        level["word_scores"],
                        previous["metadata"]["convergence_delta"],
                        level["metadata"]["convergence_delta"],
                        previous["metadata"]["output_delta"],
                        level["metadata"]["output_delta"],
                        score=r["settings"].get("score", "logit"),
                    )
                    if check != level["assessment"]:
                        raise ValueError("Numerical acceptance trace differs")
                    if check["accepted"] and index < len(r["trace"]) - 1:
                        raise ValueError("Continued after earliest acceptance")
            if r["accepted"] != r["trace"][-1]["assessment"]["accepted"]:
                raise ValueError("Final acceptance differs")
            records[r["condition"]][r["example_id"]] = r
        expected = {c["id"] for c in reference["cases"]}
        if full and any(set(rows) != expected for rows in records.values()):
            raise ValueError("Incomplete condition IDs")
        contrasts = []
        for name, rows in records.items():
            ids = paired_conditions(rows, records["reference"])
            changed = sum(
                set(
                    top_k_indices(
                        [a["importance"] for a in rows[i]["explanation"]["attributions"]], 20
                    )
                )
                != set(
                    top_k_indices(
                        [
                            a["importance"]
                            for a in records["reference"][i]["explanation"]["attributions"]
                        ],
                        20,
                    )
                )
                for i in ids
            )
            values = []
            if len(ids) >= 2:
                for removal in ("delete", "mask"):
                    for measure in ("comprehensiveness", "sufficiency"):
                        values.append(
                            {
                                "removal": removal,
                                "metric": measure,
                                "condition_minus_reference": paired_mean_difference(
                                    metric(rows, ids, removal, measure),
                                    metric(records["reference"], ids, removal, measure),
                                ),
                                "converged_minus_fixed50": paired_mean_difference(
                                    metric(rows, ids, removal, measure),
                                    metric(rows, ids, removal, measure, "fixed50_metrics"),
                                ),
                            }
                        )
            contrasts.append(
                {
                    "condition": name,
                    "accepted_n": sum(r["accepted"] for r in rows.values()),
                    "paired_n": len(ids),
                    "paired_ids": ids,
                    "excluded_from_contrast_ids": sorted(expected - set(ids)),
                    "changed_top20_n": changed,
                    "contrasts": values,
                }
            )
        groups.append({"dataset": ds, "full_protocol": full, "conditions": contrasts})
    complete = seen == {"sst2", "snli", "polemo2", "cdsc_e"} and all(
        g["full_protocol"] for g in groups
    )
    if not complete and not allow_partial:
        raise ValueError("Full four-dataset matrix required")
    result = {
        "complete": complete,
        "groups": groups,
        "interpretation": "Pointwise paired percentile intervals on jointly accepted IDs; "
        "conditional on seed42; "
        "selection may be systematic. Signed-max reduction does not preserve completeness.",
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
    r = summarize(**vars(args))
    print(json.dumps({"complete": r["complete"], "groups": len(r["groups"])}))
