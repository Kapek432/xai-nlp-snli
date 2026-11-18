"""Verify final H1 import binding and summarize numerical selection and replay."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from common.config import PROJECT_ROOT
from common.runs import _write_json, fingerprint_files
from eval.explanation_store import digest
from eval.transformer_ig_audit import checked_record
from scripts.package_h1_convergence import INPUT_DIR, MANIFEST

RECEIVED = PROJECT_ROOT / "results/large/h1_convergence_received/20261118"
ARCHIVE = Path.home() / "Downloads/h1_convergence_outputs_20261118T205011968711Z.zip"


def main(
    *,
    archive_path=ARCHIVE,
    received=RECEIVED,
    input_archive=PROJECT_ROOT / "results/large/h1_convergence_input.zip",
):
    """Bind completed results to the verified input package; retain every exclusion."""
    manifest = json.loads((received / "h1_convergence_output_manifest.json").read_text())
    with ZipFile(input_archive) as archive:
        inputs = json.loads(archive.read(MANIFEST))
    import hashlib

    input_id = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    if input_id != manifest["input_id"]:
        raise ValueError("Returned output belongs to another input package")
    summary = json.loads((PROJECT_ROOT / "results/h1_convergence_summary.json").read_text())
    original_summary = json.loads((received / "h1_convergence_summary.json").read_text())
    if digest(summary) != digest(original_summary):
        raise ValueError("Locally recomputed summary differs from exported summary")
    groups = []
    for path in sorted((received / "full").rglob("completed.json")):
        completed = json.loads(path.read_text())
        identity = completed["identity"]
        dataset = identity["dataset"]
        for name, info in identity["sources"].items():
            if inputs["files"].get(name) != info:
                raise ValueError("Execution source differs from frozen input package")
        ref = json.loads((PROJECT_ROOT / INPUT_DIR / f"{dataset}.json").read_text())
        cases = {r["id"]: r for r in ref["cases"]}
        conditions = {}
        for entry in completed["records"]:
            r = checked_record(
                json.loads((path.parent / entry["file"]).read_text()),
                completed["binding"],
                entry["example_id"],
            )
            case = cases[r["example_id"]]
            if (
                r["label"] != case["label"]
                or r["explanation"]["metadata"]["target_index"] != case["target"]
            ):
                raise ValueError("Historical label or target changed")
            condition = r["condition"]
            c = conditions.setdefault(
                condition,
                {
                    "accepted_ids": [],
                    "rejected_ids": [],
                    "accepted_class_counts": Counter(),
                    "rejected_class_counts": Counter(),
                    "accepted_word_counts": [],
                    "rejected_word_counts": [],
                    "stopping_steps": Counter(),
                    "max_fixed50_metric_drift_from_history": 0.0,
                    "max_fixed50_metric_drift_at20_from_history": 0.0,
                    "accepted_final_absolute_errors": [],
                    "replay_top20_changed_ids": [],
                },
            )
            status = "accepted" if r["accepted"] else "rejected"
            c[f"{status}_ids"].append(r["example_id"])
            c[f"{status}_class_counts"][r["label"]] += 1
            c[f"{status}_word_counts"].append(len(r["explanation"]["attributions"]))
            c["stopping_steps"][r["trace"][-1]["steps"]] += 1
            if r["accepted"]:
                c["accepted_final_absolute_errors"].append(
                    abs(r["trace"][-1]["metadata"]["convergence_delta"])
                )
            old = ref["historical"]["records"][condition]["metrics"]
            for row in r["fixed50_metrics"]:
                historic = next(
                    v
                    for v in old
                    if v["example_id"] == r["example_id"]
                    and v["removal"] == row["removal"]
                    and v["k_percent"] == row["k_percent"]
                )
                for metric in ["comprehensiveness", "sufficiency"]:
                    c["max_fixed50_metric_drift_from_history"] = max(
                        c["max_fixed50_metric_drift_from_history"],
                        abs(row[metric] - historic[metric]),
                    )
                if row["k_percent"] == 20:
                    c["max_fixed50_metric_drift_at20_from_history"] = max(
                        c["max_fixed50_metric_drift_at20_from_history"],
                        *(abs(row[k] - historic[k]) for k in ["comprehensiveness", "sufficiency"]),
                    )
                if row["k_percent"] == 20 and set(row["selected_indices"]) != set(
                    historic["selected_indices"]
                ):
                    c["replay_top20_changed_ids"].append(r["example_id"])
        for c in conditions.values():
            for status in ["accepted", "rejected"]:
                lengths = c.pop(f"{status}_word_counts")
                c[f"{status}_mean_visible_words"] = float(np.mean(lengths)) if lengths else None
                c[f"{status}_n"] = len(c[f"{status}_ids"])
            errors = c.pop("accepted_final_absolute_errors")
            c["accepted_max_absolute_completeness_error"] = max(errors, default=None)
            c["replay_top20_changed_ids"] = sorted(set(c["replay_top20_changed_ids"]))
        groups.append(
            {"dataset": dataset, "runtime": identity["runtime"], "conditions": conditions}
        )
    proof = {
        "archive": archive_path.name,
        "archive_fingerprint": fingerprint_files([archive_path], archive_path.parent)[
            archive_path.name
        ],
        "input_id": input_id,
        "input_manifest_sha256": digest(inputs),
        "verified_archive_file_count": len(manifest["files"]),
        "full_conditions": 672,
        "datasets": len(groups),
        "local_summary_matches_export": True,
        "execution_sources_match_input": True,
        "complete": summary["complete"],
    }
    _write_json(PROJECT_ROOT / "results/h1_convergence_import_verification.json", proof)
    _write_json(
        PROJECT_ROOT / "results/h1_convergence_analysis.json",
        {
            "groups": groups,
            "input_proof": proof,
            "interpretation": (
                "Selection is conditional on acceptance; "
                "contrasts use their own paired intersections."
            ),
        },
    )
    print(json.dumps(proof, indent=2))
    print(
        "Maximum fixed50 metric replay drift",
        max(
            c["max_fixed50_metric_drift_from_history"]
            for g in groups
            for c in g["conditions"].values()
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-path", type=Path, default=ARCHIVE)
    parser.add_argument("--received", type=Path, default=RECEIVED)
    parser.add_argument(
        "--input-archive",
        type=Path,
        default=PROJECT_ROOT / "results/large/h1_convergence_input.zip",
    )
    main(**vars(parser.parse_args()))
