"""Experiment 3: Calibration drift sensitivity (honest limit of Bayes thresholding)."""

from __future__ import annotations

import json
from pathlib import Path

from fulfillment_delay_triage.config import load_policy
from fulfillment_delay_triage.dataset import generate_seasonal_cycle
from fulfillment_delay_triage.model import (
    DelayRiskModel,
    adjust_prior_probability,
    compute_roc_auc,
    expected_calibration_error,
    temperature_scale,
)
from fulfillment_delay_triage.triage import (
    bayes_optimal_threshold,
    evaluate_policy_on_batch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "experiments" / "exp3_calibration_drift_sensitivity.json"


def run_experiment() -> dict:
    policy = load_policy(REPO_ROOT / "config" / "default_policy.yaml")
    train_batch, eval_batches = generate_seasonal_cycle(policy)
    model = DelayRiskModel(l2_reg=policy.model.l2_reg).fit(
        train_batch.features, train_batch.labels
    )
    shoulder_batch = next(b for b in eval_batches if b.regime == "shoulder")
    base_probs = adjust_prior_probability(
        model.predict_proba(shoulder_batch.features),
        model.train_base_rate,
        shoulder_batch.target_delay_rate,
    )
    thr_bayes = bayes_optimal_threshold(policy.economics)

    temps = [0.5, 0.75, 1.0, 1.5, 2.0]
    sweep = []
    for temp in temps:
        scaled = temperature_scale(base_probs, temp)
        roc = compute_roc_auc(shoulder_batch.labels, scaled)
        ece = expected_calibration_error(shoulder_batch.labels, scaled)
        pm = evaluate_policy_on_batch(
            policy_name=f"bayes_T_{temp}",
            batch=shoulder_batch,
            decision_probs=scaled,
            threshold=thr_bayes,
            econ=policy.economics,
            capacity_ranked=True,
        )
        sweep.append(
            {
                "temperature": temp,
                "roc_auc": round(roc, 4),
                "ece": round(ece, 4),
                "worked_total": pm.worked_total,
                "precision_pct": pm.precision_pct,
                "recall_pct": pm.recall_pct,
                "total_cost_usd": pm.total_cost_usd,
            }
        )

    calibrated_cost = next(r["total_cost_usd"] for r in sweep if r["temperature"] == 1.0)
    overconf_cost = next(r["total_cost_usd"] for r in sweep if r["temperature"] == 0.5)
    underconf_cost = next(r["total_cost_usd"] for r in sweep if r["temperature"] == 2.0)

    payload = {
        "experiment": "exp3_calibration_drift_sensitivity",
        "regime": "shoulder",
        "bayes_threshold": round(thr_bayes, 4),
        "calibrated_cost_usd": calibrated_cost,
        "overconfident_t05_cost_usd": overconf_cost,
        "underconfident_t20_cost_usd": underconf_cost,
        "overconfident_penalty_usd": round(overconf_cost - calibrated_cost, 2),
        "underconfident_penalty_usd": round(underconf_cost - calibrated_cost, 2),
        "sweep": sweep,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_experiment()
    print(
        f"[exp3] Calibrated=${res['calibrated_cost_usd']:,.2f} | "
        f"T=0.5 overconf=+${res['overconfident_penalty_usd']:,.2f} | "
        f"T=2.0 underconf=+${res['underconfident_penalty_usd']:,.2f}"
    )
