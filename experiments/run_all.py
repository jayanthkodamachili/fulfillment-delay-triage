"""Run all three deterministic fulfillment-delay-triage experiments."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp1_roc_invariance_vs_false_escalations import run_experiment as run_exp1
from experiments.exp2_policy_cost_and_capacity_audit import run_experiment as run_exp2
from experiments.exp3_calibration_drift_sensitivity import run_experiment as run_exp3


def main() -> int:
    r1 = run_exp1()
    r2 = run_exp2()
    r3 = run_exp3()
    print(
        f"[run_all] exp1 FP/TP={r1['fp_per_tp_at_2pct']} vs {r1['fp_per_tp_at_18pct']} | "
        f"exp2 savings=${r2['savings_vs_static_050_usd']:,.2f} | "
        f"exp3 T=2.0 penalty=+${r3['underconfident_penalty_usd']:,.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
