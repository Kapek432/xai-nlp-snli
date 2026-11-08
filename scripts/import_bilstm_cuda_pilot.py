"""Import verified CUDA pilot outputs without modifying the original archives."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.runs import _write_json, fingerprint_files
from neural.bilstm_pilot_import import import_cuda_pilot


def main() -> None:
    """Validate source binding, measurements and completeness before publication."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    sha = next(iter(fingerprint_files([args.results], args.results.parent).values()))["sha256"]
    destination = ROOT / "results/large/bilstm_cuda_pilot_import" / sha
    report = import_cuda_pilot(args.input, args.results, destination)
    output = ROOT / "results/bilstm_cuda_pilot_import_verification.json"
    _write_json(output, report)
    print(
        json.dumps(
            {
                "report": str(output),
                "jobs": len(report["jobs"]),
                "cuda_validated": report["cuda_validated"],
                "max_training_allocated_MiB": report["max_training_allocated_bytes"] / 2**20,
            }
        )
    )


if __name__ == "__main__":
    main()
