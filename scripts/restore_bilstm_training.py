"""Restore verified completed training artifacts without running any training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural.bilstm_backups import TrainingBackups
from neural.bilstm_bundle import verify_input


def main():
    """Restore into a fresh copy of the exact same input bundle, including offline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    bundle = verify_input(args.project_root)
    store = TrainingBackups(args.backup_dir, bundle)
    print(json.dumps(store.restore(args.project_root), indent=2))


if __name__ == "__main__":
    main()
