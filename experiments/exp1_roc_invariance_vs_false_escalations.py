"""Experiment 1: ROC-AUC invariance vs. false-escalation storm across base rates."""

from __future__ import annotations

import json
from pathlib import Path

from fulfillment_delay_triage.config import load_policy
from fulfillment_delay_triage.dataset import generate_regime_batch
from fulfillment_delay_triage.model import DelayRiskModel, compute_roc_auc
from fulfillment_delay_triage.triage import (
    calibrate_threshold_for_recall,
    evaluate_policy_on_batch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "experiments" / "exp1_roc_invariance_vs_false_escalations.json"


def run_experiment() -> dict:
    policy = load_policy(REPO_ROOT / "config" / "default_policy.yaml")
    train_days = max(1, policy.model.train_samples // policy.shipments_per_day)
    train_batch = generate_regime_batch(
        regime="train",
        label="Train (8%)",
        target_delay_rate=policy.model.train_base_rate,
        n_days=train_days,
        shipments_per_day=policy.shipments_per_day,
        seed=policy.seed,
    )
    model = DelayRiskModel(l2_reg=policy.model.l2_reg).fit(
        train_batch.features, train_batch.labels
    )

    # Peak-tuned threshold (calibrated for 75% recall at 18% delay rate)
    peak_ref = generate_regime_batch(
        regime="peak_ref",
        label="Peak (18%)",
        target_delay_rate=0.18,
        n_days=policy.days_per_regime,
        shipments_per_day=policy.shipments_per_day,
        seed=policy.seed + 303,
    )
    thr_peak = calibrate_threshold_for_recall(
        peak_ref.labels, model.predict_proba(peak_ref.features), policy.model.peak_recall_target
    )

    rates = [0.02, 0.05, 0.08, 0.12, 0.18]
    sweep = []
    for idx, rate in enumerate(rates, start=1):
        batch = generate_regime_batch(
            regime=f"rate_{int(rate * 100)}",
            label=f"{int(rate * 100)}% Base Rate",
            target_delay_rate=rate,
            n_days=policy.days_per_regime,
            shipments_per_day=policy.shipments_per_day,
            seed=policy.seed + idx * 53,
        )
        raw_probs = model.predict_proba(batch.features)
        roc = compute_roc_auc(batch.labels, raw_probs)
        pm = evaluate_policy_on_batch(
            policy_name="static_peak_tuned",
            batch=batch,
            decision_probs=raw_probs,
            threshold=thr_peak,
            econ=policy.economics,
            capacity_ranked=False,
        )
        sweep.append(
            {
                "target_base_rate_pct": round(rate * 100.0, 1),
                "realized_base_rate_pct": round(batch.realized_delay_rate * 100.0, 2),
                "roc_auc": round(roc, 4),
                "precision_pct": pm.precision_pct,
                "recall_pct": pm.recall_pct,
                "false_escalations_per_true": pm.false_escalations_per_true,
                "overflow_dropped": pm.overflow_dropped,
                "total_cost_usd": pm.total_cost_usd,
            }
        )

    rocs = [row["roc_auc"] for row in sweep]
    fp_2 = sweep[0]["false_escalations_per_true"]
    fp_18 = sweep[-1]["false_escalations_per_true"]
    payload = {
        "experiment": "exp1_roc_invariance_vs_false_escalations",
        "peak_tuned_threshold": thr_peak,
        "roc_auc_min": round(min(rocs), 4),
        "roc_auc_max": round(max(rocs), 4),
        "roc_auc_spread": round(max(rocs) - min(rocs), 4),
        "fp_per_tp_at_2pct": fp_2,
        "fp_per_tp_at_18pct": fp_18,
        "fp_per_tp_multiplier": round(fp_2 / fp_18, 2),
        "precision_at_2pct": sweep[0]["precision_pct"],
        "precision_at_18pct": sweep[-1]["precision_pct"],
        "sweep": sweep,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_experiment()
    print(
        f"[exp1] ROC spread={res['roc_auc_spread']:.4f} | "
        f"FP/TP 2%={res['fp_per_tp_at_2pct']} vs 18%={res['fp_per_tp_at_18pct']} "
        f"({res['fp_per_tp_multiplier']}x)"
    )
