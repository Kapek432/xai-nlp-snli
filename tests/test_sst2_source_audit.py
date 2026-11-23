import pandas as pd
import pytest

from scripts.audit_sst2_sources import audit_frames, source_index, tree_phrases


def test_exact_subtrees_not_arbitrary_substrings():
    root, phrases = tree_phrases("(3 (2 a) (4 (3 good) (2 film)))")
    assert root == "a good film"
    assert "good film" in phrases
    assert "a good" not in phrases
    assert tree_phrases(r"(2 good\/bad)")[0] == "good/bad"
    assert tree_phrases("(2 (2 -LRB-) (3 WOW))")[0] == "( wow"
    with pytest.raises(ValueError):
        tree_phrases("(2 broken")


def test_ambiguous_source_candidates_do_not_establish_test_leakage(tmp_path):
    for split, trees in {
        "train": ["(3 (2 a) (4 good))", "(3 (2 very) (4 good))"],
        "dev": ["(3 (2 another) (4 good))"],
        "test": ["(3 (2 quite) (4 good))"],
    }.items():
        (tmp_path / f"{split}.txt").write_text("\n".join(trees) + "\n")
    index, roots = source_index(tmp_path)
    frames = {
        s: pd.DataFrame({"text": texts})
        for s, texts in {
            "train": ["good"],
            "val": ["a good"],
            "test": ["another good", "missing"],
        }.items()
    }
    summary, records = audit_frames(frames, index, roots)
    assert len(records[0]["candidates"]) == 4
    assert len(records[0]["expected_split_candidates"]) == 2
    assert records[0]["full_root_matches"] == []
    assert summary["shared_original_train_candidate_trees"] == 1
    assert summary["splits"]["test"]["unmatched_rows"] == 1
    assert summary["splits"]["test"]["full_root_matches_by_source_split"]["dev"] == 1
