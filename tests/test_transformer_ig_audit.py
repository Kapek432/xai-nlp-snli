"""Numerical acceptance, matching and immutable resume checks for IG controls."""

import numpy as np
import pytest

from eval.transformer_ig_audit import assess_convergence, checked_record


def test_summary_rejects_relabelled_completion_identity(tmp_path, monkeypatch):
    import json

    from eval.explanation_store import digest
    from scripts import summarize_transformer_ig_audit as module
    from scripts.package_transformer_ig_audit import INPUTS

    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    reference = {"runs": {}}
    directory = tmp_path / INPUTS
    directory.mkdir(parents=True)
    (directory / "sst2.json").write_text(json.dumps(reference))
    progress = tmp_path / "progress"
    progress.mkdir()
    identity = {"dataset": "sst2", "seed": 42, "reference_sha256": digest(reference)}
    (progress / "completed.json").write_text(
        json.dumps(
            {
                "complete": True,
                "full_protocol": False,
                "identity": identity,
                "binding": "wrong",
            }
        )
    )
    with pytest.raises(ValueError, match="identity checksum"):
        module.summarize(progress, tmp_path / "out.json", allow_partial=True)


def test_cancelling_word_errors_do_not_pass_completeness_only():
    result = assess_convergence([1, 2], [2, 1], 0, 0, 3, 3, score="logit")
    assert not result["accepted"]
    assert result["completeness_ok"]
    assert not result["words_stable"]


def test_stable_accurate_words_pass_but_both_levels_must_be_accurate():
    args = ([1, 2, 3], [1.00001, 2, 3], 0, 0.00001, 6, 6)
    assert assess_convergence(*args, score="logit")["accepted"]
    assert not assess_convergence(*args[:2], 1, 0, 6, 6, score="logit")["accepted"]


def test_probability_tolerance_is_stricter_and_nonfinite_rejected():
    assert not assess_convergence([0.2], [0.2], 0.002, 0.002, 0.2, 0.2, score="probability")[
        "accepted"
    ]
    with pytest.raises(ValueError):
        assess_convergence([np.nan], [1], 0, 0, 1, 1, score="logit")


def test_resume_binds_payload_to_identity_and_checksum():
    from eval.explanation_store import digest

    payload = {"binding": "right", "example_id": "id", "trace": []}
    envelope = {"payload": payload, "sha256": digest(payload)}
    assert checked_record(envelope, "right", "id") == payload
    with pytest.raises(ValueError):
        checked_record(envelope, "wrong", "id")
    payload["trace"].append(123)
    with pytest.raises(ValueError):
        checked_record(envelope, "right", "id")


def test_real_tiny_checkpoint_audit_keeps_rejected_cases_and_both_metric_modes():
    from dataclasses import asdict

    from explain.ig import explain_ig
    from scripts.run_transformer_ig_audit import _one
    from tests.test_transformer import tiny_wrapper

    model = tiny_wrapper()
    item = "a good film"
    old = explain_ig(model, [item], task="sst2", n_steps=8)[0]
    target = old.metadata["target_index"]
    reference = {
        "target_index": target,
        "original_target_probability": float(model.predict_proba([item])[0, target]),
        "attributions": [asdict(a) for a in old.attributions],
    }
    record = _one(
        model,
        item,
        reference,
        score="probability",
        steps=[2],
        batch_size=1,
        binding="test",
        identifier="id",
    )
    assert not record["accepted"]
    assert record["stop_reason"] == "step_budget"
    assert len(record["metrics"]) == len(record["historical_replay"]) == 10
    assert {r["removal"] for r in record["metrics"]} == {"delete", "mask"}
    assert record["target"] == target
    reference["original_target_probability"] += 0.01
    with pytest.raises(ValueError, match="probability differs"):
        _one(
            model,
            item,
            reference,
            score="logit",
            steps=[2],
            batch_size=1,
            binding="test",
            identifier="id",
        )
