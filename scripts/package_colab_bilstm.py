"""Build or safely extract a portable verified BiLSTM input bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.archives import extract_verified, verified_archive
from neural.bilstm_bundle import MANIFEST, build_input, export_pilot, verify_input


def main() -> None:
    """Create a new archive or restore into a fresh compatible project directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--export-pilot", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--datasets", nargs="+", default=["sst2", "snli", "polemo2", "cdsc_e"])
    parser.add_argument("--extract", type=Path, help="Existing ZIP to verify and restore")
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.export_pilot:
        if not args.output or args.extract or args.destination:
            parser.error("export-pilot requires only output and optional device")
        result = export_pilot(ROOT, args.output, args.device)
        print(
            json.dumps(
                {key: result[key] for key in ("bundle_id", "device", "complete", "cuda_validated")}
            )
        )
        return
    if args.extract:
        if not args.destination or args.output:
            parser.error("extract requires destination and no output")
        extract_verified(args.extract, MANIFEST, args.destination)
        manifest = verify_input(args.destination)
    else:
        if not args.output or args.destination:
            parser.error("build requires output and no destination")
        build_input(ROOT, args.output, args.datasets)
        with verified_archive(args.output, MANIFEST) as (_, manifest):
            pass
    print(
        json.dumps(
            {
                "bundle_id": manifest["bundle_id"],
                "files": len(manifest["files"]),
                "pilot_jobs": len(manifest["pilot_jobs"]),
                "datasets": manifest["datasets"],
            }
        )
    )


if __name__ == "__main__":
    main()
