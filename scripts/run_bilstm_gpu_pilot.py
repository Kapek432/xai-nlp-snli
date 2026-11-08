"""Run isolated portable BiLSTM CUDA checks, or explicitly marked CPU diagnostics."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.runs import _write_json, fingerprint_files
from neural.bilstm_bundle import MANIFEST, verify_input
from neural.bilstm_cuda_pilot import pilot_one


def main() -> None:
    """Validate the bundle before starting any bounded computation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dataset", choices=["sst2", "snli", "polemo2", "cdsc_e"])
    parser.add_argument("--embedding", choices=["scratch", "glove", "fasttext"])
    parser.add_argument("--architecture", choices=["text", "a", "b"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = verify_input(ROOT)
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; CPU diagnostic requires explicit --device cpu")
    directory = ROOT / "results/bilstm_gpu_pilot" / manifest["bundle_id"]
    directory.mkdir(parents=True, exist_ok=True)
    if args.all:
        jobs = []
        for index, job in enumerate(manifest["pilot_jobs"], 1):
            output = directory / (
                "--".join(job[k] for k in ("dataset", "architecture", "embedding"))
                + f"--{args.device}.json"
            )
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--dataset",
                    job["dataset"],
                    "--embedding",
                    job["embedding"],
                    "--architecture",
                    job["architecture"],
                    "--device",
                    args.device,
                    "--output",
                    str(output),
                ],
                check=True,
            )
            result = json.loads(output.read_text())
            if result["bundle_id"] != manifest["bundle_id"] or result["device"] != args.device:
                raise ValueError("Foreign pilot context")
            jobs.append(result)
            summary = {
                "bundle_id": manifest["bundle_id"],
                "device": args.device,
                "complete": len(jobs) == len(manifest["pilot_jobs"]),
                "cuda_validated": args.device == "cuda"
                and len(jobs) == len(manifest["pilot_jobs"]),
                "expected_jobs": len(manifest["pilot_jobs"]),
                "jobs": jobs,
                "input_manifest_fingerprint": fingerprint_files([ROOT / MANIFEST], ROOT),
            }
            _write_json(directory / f"summary--{args.device}.json", summary)
            print(f"Completed {index}/{len(manifest['pilot_jobs'])}: {job}", flush=True)
    else:
        job = {
            "dataset": args.dataset,
            "embedding": args.embedding,
            "architecture": args.architecture,
        }
        if job not in manifest["pilot_jobs"] or not args.output:
            parser.error("select an exact bundled dataset/embedding/architecture and output")
        result = pilot_one(
            ROOT, args.dataset, args.embedding, args.architecture, device=args.device
        )
        result["bundle_id"] = manifest["bundle_id"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.output, result)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "device": args.device,
                    "cuda_validated": result["cuda_validated"],
                }
            )
        )


if __name__ == "__main__":
    main()
