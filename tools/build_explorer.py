"""Build zero-CDN interactive GitHub Pages explorer (docs/index.html) from JSON receipts."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "docs" / "experiments"
TPL_PATH = REPO_ROOT / "tools" / "templates" / "explorer.html"
OUT_PATH = REPO_ROOT / "docs" / "index.html"


def main() -> int:
    payload = {
        "metrics": json.loads((REPO_ROOT / "docs" / "metrics.json").read_text(encoding="utf-8"))[
            "metrics"
        ],
        "exp1": json.loads(
            (EXP_DIR / "exp1_roc_invariance_vs_false_escalations.json").read_text(encoding="utf-8")
        ),
        "exp2": json.loads(
            (EXP_DIR / "exp2_policy_cost_and_capacity_audit.json").read_text(encoding="utf-8")
        ),
        "exp3": json.loads(
            (EXP_DIR / "exp3_calibration_drift_sensitivity.json").read_text(encoding="utf-8")
        ),
    }
    html = TPL_PATH.read_text(encoding="utf-8").replace("__DATA_JSON__", json.dumps(payload))
    OUT_PATH.write_text(html, encoding="utf-8")
    rel = OUT_PATH.relative_to(REPO_ROOT)
    print(f"[build_explorer] Wrote interactive GitHub Pages explorer to {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
