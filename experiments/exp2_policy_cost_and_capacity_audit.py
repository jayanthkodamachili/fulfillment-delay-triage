"""Experiment 2: 90-day seasonal policy cost, recall, and ops queue capacity audit."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from fulfillment_delay_triage.config import load_policy
from fulfillment_delay_triage.triage import audit_seasonal_policies

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "experiments" / "exp2_policy_cost_and_capacity_audit.json"


def run_experiment() -> dict:
    policy = load_policy(REPO_ROOT / "config" / "default_policy.yaml")
    _, results = audit_seasonal_policies(policy)

    totals: dict[str, dict[str, float | int]] = {}
    for reg in results:
        for pm in reg.policies:
            agg = totals.setdefault(
                pm.policy_name,
                {
                    "total_cost_usd": 0.0,
                    "expedite_cost_usd": 0.0,
                    "sla_penalty_usd": 0.0,
                    "overflow_penalty_usd": 0.0,
                    "overflow_dropped": 0,
                    "true_positives": 0,
                    "false_positives": 0,
                    "false_negatives": 0,
                },
            )
            agg["total_cost_usd"] = round(float(agg["total_cost_usd"]) + pm.total_cost_usd, 2)
            agg["expedite_cost_usd"] = round(
                float(agg["expedite_cost_usd"]) + pm.expedite_cost_usd, 2
            )
            agg["sla_penalty_usd"] = round(
                float(agg["sla_penalty_usd"]) + pm.sla_penalty_usd, 2
            )
            agg["overflow_penalty_usd"] = round(
                float(agg["overflow_penalty_usd"]) + pm.overflow_penalty_usd, 2
            )
            agg["overflow_dropped"] = int(agg["overflow_dropped"]) + pm.overflow_dropped
            agg["true_positives"] = int(agg["true_positives"]) + pm.true_positives
            agg["false_positives"] = int(agg["false_positives"]) + pm.false_positives
            agg["false_negatives"] = int(agg["false_negatives"]) + pm.false_negatives

    bayes_cost = float(totals["bayes_cost_capacity"]["total_cost_usd"])
    static_050_cost = float(totals["static_050"]["total_cost_usd"])
    static_offpeak_cost = float(totals["static_offpeak_tuned"]["total_cost_usd"])
    static_peak_cost = float(totals["static_peak_tuned"]["total_cost_usd"])

    savings_vs_050 = round(static_050_cost - bayes_cost, 2)
    savings_vs_050_pct = round(100.0 * savings_vs_050 / static_050_cost, 2)
    savings_vs_peak = round(static_peak_cost - bayes_cost, 2)
    savings_vs_peak_pct = round(100.0 * savings_vs_peak / static_peak_cost, 2)

    offpeak_res = next(r for r in results if r.regime == "off_peak")
    peak_res = next(r for r in results if r.regime == "peak")
    offpeak_peak_pol = next(p for p in offpeak_res.policies if p.policy_name == "static_peak_tuned")
    peak_offpeak_pol = next(
        p for p in peak_res.policies if p.policy_name == "static_offpeak_tuned"
    )

    payload = {
        "experiment": "exp2_policy_cost_and_capacity_audit",
        "total_shipments_90d": sum(r.n_shipments for r in results),
        "daily_triage_capacity": policy.economics.daily_triage_capacity,
        "bayes_90d_cost_usd": bayes_cost,
        "static_050_90d_cost_usd": static_050_cost,
        "static_offpeak_90d_cost_usd": static_offpeak_cost,
        "static_peak_90d_cost_usd": static_peak_cost,
        "savings_vs_static_050_usd": savings_vs_050,
        "savings_vs_static_050_pct": savings_vs_050_pct,
        "savings_vs_static_peak_usd": savings_vs_peak,
        "savings_vs_static_peak_pct": savings_vs_peak_pct,
        "offpeak_peak_tuned_fp_per_tp": offpeak_peak_pol.false_escalations_per_true,
        "peak_offpeak_tuned_recall_pct": peak_offpeak_pol.recall_pct,
        "offpeak_roc_auc": offpeak_res.roc_auc,
        "peak_roc_auc": peak_res.roc_auc,
        "policy_totals_90d": totals,
        "regimes": [dataclasses.asdict(r) for r in results],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_experiment()
    print(
        f"[exp2] 90d cost: bayes=${res['bayes_90d_cost_usd']:,.2f} vs "
        f"static_050=${res['static_050_90d_cost_usd']:,.2f} "
        f"(saves ${res['savings_vs_static_050_usd']:,.2f} / {res['savings_vs_static_050_pct']}%)"
    )
