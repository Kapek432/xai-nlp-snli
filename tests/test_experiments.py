"""Experiment identities distinguish model variants, training and XAI repetitions."""

import copy
import json

import pytest

from common.config import load_config
from common.experiments import (
    ExperimentIdentity,
    ModelVariant,
    ablation_grid,
    model_variants,
    training_jobs,
)
from common.runs import ExperimentRun


def test_protocol_covers_all_models_embeddings_and_nli_architectures():
    config = load_config()
    variants = model_variants(config)
    assert len(variants) == 25
    assert len({v.variant_id for v in variants}) == 25
    assert {
        d: sum(v.dataset_id == d for v in variants) for d in ["sst2", "snli", "polemo2", "cdsc_e"]
    } == {
        "sst2": 5,
        "snli": 9,
        "polemo2": 4,
        "cdsc_e": 7,
    }
    assert {
        (v.architecture, v.embedding)
        for v in variants
        if v.dataset_id == "snli" and v.family == "bilstm"
    } == {
        (architecture, embedding)
        for architecture in ["a", "b"]
        for embedding in ["scratch", "glove", "fasttext"]
    }
    assert not any(
        v.embedding == "glove" and v.dataset_id in ["polemo2", "cdsc_e"] for v in variants
    )


def test_training_plan_keeps_three_seeds_and_does_not_mark_any_job_completed():
    jobs = training_jobs(load_config())
    assert len(jobs) == 75 and len({j.experiment_id for j in jobs}) == 75
    assert {j.training_seed for j in jobs} == {42, 43, 44}
    assert all(j.phase == "train" for j in jobs)


def test_identity_hash_is_canonical_and_captures_full_checkpoint_and_method_context():
    variant = ModelVariant("snli", "bilstm", "a", "scratch")
    parameters = {"n_steps": 64, "score": "logit"}
    first = ExperimentIdentity(
        "stage3_v1",
        variant,
        42,
        "xai",
        method="ig",
        cohort_id="full_v1/slow",
        checkpoint_sha256="a" * 64,
        parameters=parameters,
    )
    same = ExperimentIdentity(
        "stage3_v1",
        variant,
        42,
        "xai",
        method="ig",
        cohort_id="full_v1/slow",
        checkpoint_sha256="a" * 64,
        parameters={"score": "logit", "n_steps": 64},
    )
    assert first.experiment_id == same.experiment_id
    parameters["n_steps"] = 1
    assert first.to_dict()["parameters"]["n_steps"] == 64
    for field, value in [
        ("training_seed", 43),
        ("checkpoint_sha256", "b" * 64),
        ("cohort_id", "full_v1/full"),
        ("method_seed", 101),
    ]:
        values = dict(
            protocol_id="stage3_v1",
            variant=variant,
            training_seed=42,
            phase="xai",
            method="ig",
            cohort_id="full_v1/slow",
            checkpoint_sha256="a" * 64,
            parameters={"n_steps": 64, "score": "logit"},
        )
        values[field] = value
        assert ExperimentIdentity(**values).experiment_id != first.experiment_id


@pytest.mark.parametrize(
    "variant",
    [
        ("polemo2", "distilbert", "text", "pretrained"),
        ("sst2", "herbert", "text", "pretrained"),
        ("sst2", "bilstm", "b", "scratch"),
        ("cdsc_e", "bilstm", "a", "glove"),
        ("sst2", "tfidf", "text", "scratch"),
        ("snli", "tfidf", "b", "none"),
    ],
)
def test_inapplicable_model_variants_are_rejected(variant):
    with pytest.raises(ValueError):
        ModelVariant(*variant)


@pytest.mark.parametrize(
    "overrides",
    [
        {"protocol_id": "../escape"},
        {"training_seed": True},
        {"training_seed": -1},
        {"phase": "xai"},
        {"method": "ig"},
        {"parameters": {"value": float("nan")}},
    ],
)
def test_incomplete_or_unsafe_experiment_identity_is_rejected(overrides):
    values = dict(
        protocol_id="stage3_v1",
        variant=ModelVariant("sst2", "bilstm", "text", "scratch"),
        training_seed=42,
        phase="train",
    )
    values.update(overrides)
    with pytest.raises(ValueError):
        ExperimentIdentity(**values)


def test_artifact_paths_separate_protocol_variant_seed_and_run(tmp_path):
    identity = ExperimentIdentity(
        "stage3_v1", ModelVariant("sst2", "bilstm", "text", "scratch"), 42, "train"
    )
    path = identity.artifact_directory(tmp_path, "run-123")
    assert path.is_relative_to(tmp_path)
    assert "seed-42" in path.parts and identity.variant.variant_id in path.parts
    with pytest.raises(ValueError):
        identity.artifact_directory(tmp_path, "../escape")


def test_ablation_grid_contains_all_four_axes_and_is_not_frozen_without_validation():
    config = load_config()
    grid = ablation_grid(config)
    assert len(grid) == 72
    assert {g["aggregation"] for g in grid} == {"sum", "mean", "max"}
    assert {g["score"] for g in grid} == {"logit", "probability"}
    assert {g["baseline"] for g in grid} == {"pad", "zero", "mean_training_embedding"}
    assert {g["n_steps"] for g in grid} == {16, 32, 64, 128}
    with pytest.raises(ValueError, match="validation"):
        ablation_grid(config, require_frozen=True)
    frozen = copy.deepcopy(config)
    frozen["experiment_protocol"]["ablations"]["status"] = "frozen"
    with pytest.raises(ValueError, match="validation"):
        ablation_grid(frozen, require_frozen=True)


def test_experiment_run_records_identity_without_changing_legacy_runs(tmp_path):
    identity = ExperimentIdentity(
        "stage3_v1", ModelVariant("sst2", "bilstm", "text", "scratch"), 42, "train"
    )
    with ExperimentRun(
        tmp_path, tmp_path / "results", "train", {"seed": 42}, [], experiment=identity
    ) as run:
        output = run.directory / "metrics.json"
        output.write_text("{}")
        run.publish({output: run.results_dir / "metrics.json"})
    manifest = json.loads((run.results_dir / "train_run.json").read_text())
    assert manifest["experiment"] == identity.to_dict()
    with pytest.raises(ValueError, match="seed"):
        ExperimentRun(
            tmp_path, tmp_path / "invalid", "train", {"seed": 43}, [], experiment=identity
        )
    assert not (tmp_path / "invalid").exists()


def test_registry_assigns_seeds_only_to_stochastic_methods_and_keeps_grid_pending():
    from scripts.plan_experiments import build_registry

    registry = build_registry(load_config())
    assert registry["counts"] == {"variants": 25, "training_jobs": 75, "ig_ablation_candidates": 72}
    assert registry["final_evaluation_allowed"] is False
    for variant in registry["variants"]:
        for method in variant["methods"]:
            assert method["method_seeds"] == (
                [101, 102, 103]
                if method["method"] == "random" or method["method"] in {"lime", "shap"}
                else [None]
            )
            if method["method"] == "attention_rollout":
                assert variant["family"] in {"distilbert", "herbert"}
            if method["method"] == "linear_weights":
                assert variant["family"] == "tfidf"


def test_experiment_runs_preserve_legacy_files_and_separate_parameter_changes(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "metrics.json").write_text("legacy metrics")
    (results / "train_run.json").write_text("legacy manifest")
    destinations = []
    for lr in [0.01, 0.02]:
        identity = ExperimentIdentity(
            "stage3_v1",
            ModelVariant("sst2", "bilstm", "text", "scratch"),
            42,
            "train",
            parameters={"lr": lr},
        )
        with ExperimentRun(
            tmp_path, results, "train", {"seed": 42}, [], experiment=identity
        ) as run:
            artifact = run.directory / "metrics.json"
            artifact.write_text(str(lr))
            run.publish({artifact: run.results_dir / "metrics.json"})
            destinations.append(run.results_dir)
    assert len(set(destinations)) == 2
    assert (results / "metrics.json").read_text() == "legacy metrics"
    assert (results / "train_run.json").read_text() == "legacy manifest"


def test_experiment_run_refuses_publication_to_legacy_paths(tmp_path):
    identity = ExperimentIdentity(
        "stage3_v1", ModelVariant("sst2", "bilstm", "text", "scratch"), 42, "train"
    )
    with pytest.raises(ValueError, match="namespace"):
        with ExperimentRun(
            tmp_path, tmp_path / "results", "train", {"seed": 42}, [], experiment=identity
        ) as run:
            artifact = run.directory / "metrics.json"
            artifact.write_text("{}")
            run.publish({artifact: tmp_path / "results/metrics.json"})
