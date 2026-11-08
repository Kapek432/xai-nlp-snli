"""Freeze validation-only cohorts, CPU budgets and final-model IG job identities."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural.bilstm_ig_validation import build_plan


def main():
    """Create a reviewable plan without executing any prediction or explanation."""
    plan = build_plan(ROOT)
    path = ROOT / "results/bilstm_ig_validation_plan.json"
    text = json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise ValueError(
            "Different plan already exists; preserve it before preparing a new version"
        )
    path.write_text(text)
    print(
        json.dumps(
            {
                "plan_id": plan["plan_id"],
                "cases": len(plan["jobs"]),
                "quadratures": 2 * len(plan["jobs"]),
                "path": str(path),
            }
        )
    )


if __name__ == "__main__":
    main()
