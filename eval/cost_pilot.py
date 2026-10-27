"""Validation length cohorts and explicitly scoped process high-water measurements."""

from __future__ import annotations

import platform
import resource

import pandas as pd
import torch

from common.perturbations import input_words
from common.tasks import get_dataset
from eval.explanation_store import digest


def select_length_pilot(frame: pd.DataFrame, dataset: str, *, count: int = 10) -> pd.DataFrame:
    """Select equally spaced length ranks without consulting labels.

    Args:
        frame: Prepared validation split with canonical input columns.
        dataset: Canonical dataset identifier.
        count: Required number of distinct source rows, between one and pool size.

    Returns:
        Selected rows in increasing raw word-count order, with stable validation IDs.

    Raises:
        ValueError: If count exceeds the available pool or is not a positive integer.
    """
    if type(count) is not int or not 1 <= count <= len(frame):
        raise ValueError("Pilot count must be a positive integer no greater than validation size")
    spec = get_dataset(dataset)
    items = (
        frame.text.tolist()
        if spec.task_type == "sentiment"
        else list(zip(frame.premise, frame.hypothesis, strict=True))
    )
    lengths = [len(input_words(item)) for item in items]
    order = sorted(range(len(items)), key=lambda i: (lengths[i], i))
    ranks = (
        [(len(order) - 1) // 2]
        if count == 1
        else [i * (len(order) - 1) // (count - 1) for i in range(count)]
    )
    positions = [order[i] for i in ranks]
    result = frame.iloc[positions].copy().reset_index(drop=True)
    result["pilot_source_index"] = positions
    result["pilot_word_count"] = [lengths[i] for i in positions]
    result["example_id"] = [f"{dataset}:val-cost:{i}:{digest(items[i])[:16]}" for i in positions]
    return result


def process_peak_rss_bytes() -> int:
    """Return process lifetime RSS high-water, including interpreter and model loading."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def summarize_cost(rows: list[dict]) -> dict:
    """Summarize original measured rows, preserving distinct resumed invocation scopes.

    Args:
        rows: Complete measured example payloads.

    Returns:
        Descriptive times and per-invocation process peak RSS; no population extrapolation.
    """
    times = [row["cost_measurement"] for row in rows]
    invocations = {}
    for value in times:
        key = value["measurement_run_id"]
        invocations.setdefault(key, []).append(value)
    for values in invocations.values():
        for value in values:
            if "cuda_peak_allocated_bytes" in value:
                if value["cuda_peak_reserved_bytes"] < value["cuda_peak_allocated_bytes"]:
                    raise ValueError("CUDA reserved peak is below allocated peak")
    return {
        "example_n": len(rows),
        "explanation_seconds_total": sum(t["explanation_seconds"] for t in times),
        "metrics_seconds_total": sum(t["metrics_seconds"] for t in times),
        "measurement_invocations_n": len(invocations),
        "invocations": [
            {
                "measurement_run_id": key,
                "measured_n": len(values),
                "process_lifetime_peak_rss_bytes": max(t["process_peak_rss_bytes"] for t in values),
                "model_load_seconds": values[0]["model_load_seconds"],
                "prediction_warmup_seconds": values[0]["prediction_warmup_seconds"],
                **(
                    {
                        key: max(v[key] for v in values)
                        for key in ("cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes")
                    }
                    if "cuda_peak_allocated_bytes" in values[0]
                    else {}
                ),
            }
            for key, values in sorted(invocations.items())
        ],
        "memory_scope": "process_lifetime_high_water_includes_interpreter_model_and_prior_rows",
        "timing_scope": "prediction_warmup_only_first_method_call_overhead_included",
        "sampling_scope": "purposive_validation_length_ranks_not_population_mean",
    }


def synchronize_device(device: torch.device) -> None:
    """Wait for outstanding CUDA work; CPU calls are already synchronous."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_device_peak(device: torch.device) -> None:
    """Reset CUDA allocator peaks to current model/pool allocation before one example."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def device_peak_memory(device: torch.device) -> dict[str, int]:
    """Read CUDA peak bytes, including model allocation and the retained allocator pool."""
    if device.type != "cuda":
        return {}
    return {
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
