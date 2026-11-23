"""Audit SST source-tree phrase memberships without changing historical splits."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from common.config import PROJECT_ROOT
from eval.xai_figure_data import fingerprint

SOURCE_URL = "https://nlp.stanford.edu/sentiment/trainDevTestTrees_PTB.zip"


def normalize(text: str) -> str:
    """Normalize PTB brackets/case/spacing, retaining punctuation and word boundaries."""
    for token, value in {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]"}.items():
        text = text.replace(token, value)
    text = re.sub(r"\\+([/*])", r"\1", text)
    return " ".join(text.lower().split())


def tree_phrases(tree: str) -> tuple[str, set[str]]:
    """Parse a labeled SST tree and return its root yield and all exact subtree yields."""
    tokens = re.findall(r"\(|\)|[^\s()]+", tree)
    position = 0
    phrases = set()

    def parse() -> list[str]:
        nonlocal position
        if position >= len(tokens) or tokens[position] != "(":
            raise ValueError("Expected labeled tree opening")
        position += 1
        if position >= len(tokens) or not tokens[position].isdigit():
            raise ValueError("Expected numeric SST label")
        position += 1
        words = []
        while position < len(tokens) and tokens[position] != ")":
            if tokens[position] == "(":
                words.extend(parse())
            else:
                words.append(tokens[position])
                position += 1
        if position >= len(tokens) or not words:
            raise ValueError("Unclosed or empty tree")
        position += 1
        phrases.add(normalize(" ".join(words)))
        return words

    root = normalize(" ".join(parse()))
    if position != len(tokens):
        raise ValueError("Trailing tree content")
    return root, phrases


def source_index(directory: Path) -> tuple[dict, dict]:
    """Index all source memberships, keeping each split and tree-line ID distinct."""
    index, roots = defaultdict(set), {}
    for split in ["train", "dev", "test"]:
        path = directory / f"{split}.txt"
        for line, text in enumerate(path.read_text().splitlines(), 1):
            root, phrases = tree_phrases(text)
            source_id = f"{split}:{line}"
            roots[source_id] = root
            for phrase in phrases:
                index[phrase].add(source_id)
    return index, roots


def audit_frames(frames: dict, index: dict, roots: dict) -> tuple[dict, list]:
    """Report candidate memberships, never resolving ambiguous phrase origin by guesswork."""
    summaries, records, touched, unique_touched, global_unique = {}, [], {}, {}, {}
    for split, frame in frames.items():
        split_records = []
        memberships = set()
        expected_split = "dev" if split == "test" else "train"
        for row, text in enumerate(frame.text):
            normalized = normalize(text)
            candidates = sorted(index.get(normalized, set()))
            expected = [s for s in candidates if s.startswith(expected_split + ":")]
            full_roots = [s for s in candidates if roots[s] == normalized]
            memberships.update(expected)
            record = dict(
                split=split,
                row=row,
                text=text,
                candidates=candidates,
                expected_original_split=expected_split,
                expected_split_candidates=expected,
                full_root_matches=full_roots,
            )
            records.append(record)
            split_records.append(record)
        touched[split] = memberships
        global_unique[split] = {
            r["candidates"][0] for r in split_records if len(r["candidates"]) == 1
        }
        unique_touched[split] = {
            r["expected_split_candidates"][0]
            for r in split_records
            if len(r["expected_split_candidates"]) == 1
        }
        summaries[split] = dict(
            n=len(frame),
            matched_rows=sum(bool(r["candidates"]) for r in split_records),
            unmatched_rows=sum(not r["candidates"] for r in split_records),
            ambiguous_rows=sum(len(r["candidates"]) > 1 for r in split_records),
            expected_split_matched_rows=sum(
                bool(r["expected_split_candidates"]) for r in split_records
            ),
            expected_split_ambiguous_rows=sum(
                len(r["expected_split_candidates"]) > 1 for r in split_records
            ),
            unique_candidate_source_trees=len(memberships),
            candidate_membership_rows_by_source_split={
                s: sum(any(x.startswith(s + ":") for x in r["candidates"]) for r in split_records)
                for s in ["train", "dev", "test"]
            },
            full_root_matches_by_source_split={
                s: sum(
                    any(x.startswith(s + ":") for x in r["full_root_matches"])
                    for r in split_records
                )
                for s in ["train", "dev", "test"]
            },
        )
    return dict(
        splits=summaries,
        shared_original_train_candidate_trees=len(touched["train"] & touched["val"]),
        shared_trees_supported_by_globally_unique_membership=len(
            global_unique["train"] & global_unique["val"]
        ),
        shared_original_train_trees_supported_by_unique_membership=len(
            unique_touched["train"] & unique_touched["val"]
        ),
        interpretation="Candidate memberships, not resolved provenance for ambiguous phrases; "
        "cross-split subtree matches alone do not establish test leakage.",
    ), records


def main() -> None:
    """Run exact tree audit when sources exist, otherwise publish an explicit blocker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=PROJECT_ROOT / "data/raw/trees")
    parser.add_argument(
        "--unavailable-reason", default="Official original SST trees not present locally"
    )
    args = parser.parse_args()
    root = PROJECT_ROOT
    paths = {s: root / "data/processed/sst2" / f"{s}.parquet" for s in ["train", "val", "test"]}
    frames = {s: pd.read_parquet(p) for s, p in paths.items()}
    provenance = {str(p.relative_to(root)): fingerprint(p) for p in paths.values()}
    summary = dict(
        source_url=SOURCE_URL,
        mirror_url_template="https://allennlp.s3.amazonaws.com/datasets/sst/{split}.txt",
        source_note="Official Stanford host unavailable; AllenNLP mirror, pinned by SHA-256",
        input_fingerprints=provenance,
        normalization="PTB brackets/escaped slash/star mapping; lowercase; whitespace collapse",
        unchanged_protocol="Local train/val from GLUE train text groups; test=GLUE validation",
        local_rows={s: len(f) for s, f in frames.items()},
    )
    out = root / "results/large/sst2_source_audit"
    out.mkdir(parents=True, exist_ok=True)
    missing = [
        str(args.source_dir / f"{s}.txt")
        for s in ["train", "dev", "test"]
        if not (args.source_dir / f"{s}.txt").is_file()
    ]
    if missing:
        summary.update(
            status="source_unavailable",
            reason=args.unavailable_reason,
            missing_files=missing,
            source_overlap_counts=None,
        )
    else:
        index, roots = source_index(args.source_dir)
        results, records = audit_frames(frames, index, roots)
        for s in ["train", "dev", "test"]:
            p = args.source_dir / f"{s}.txt"
            provenance[str(p)] = fingerprint(p)
        (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        (out / "source_roots.json").write_text(json.dumps(roots, indent=2) + "\n")
        summary.update(
            status="completed",
            source_overlap_counts=results,
            source_tree_counts={
                s: sum(k.startswith(s + ":") for k in roots) for s in ["train", "dev", "test"]
            },
        )
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    target = root / "results/sst2_source_audit.json"
    target.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(target)


if __name__ == "__main__":
    main()
