"""Base-rate and capacity-aware fulfillment delay triage evaluation engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import EconomicsConfig, TriagePolicyConfig
from .dataset import ShipmentBatch, generate_seasonal_cycle
from .model import (
    DelayRiskModel,
    adjust_prior_probability,
    brier_score,
    compute_roc_auc,
    expected_calibration_error,
)


@dataclass(frozen=True)
class PolicyMetrics:
    policy_name: str
    regime: str
    base_rate_pct: float
    roc_auc: float
    threshold_used: float
    escalated_total: int
    worked_total: int
    overflow_dropped: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision_pct: float
    recall_pct: float
    false_escalations_per_true: float
    expedite_cost_usd: float
    sla_penalty_usd: float
    overflow_penalty_usd: float
    total_cost_usd: float


@dataclass(frozen=True)
class RegimeAuditResult:
    regime: str
    label: str
    n_shipments: int
    realized_base_rate_pct: float
    roc_auc: float
    brier_raw: float
    brier_adjusted: float
    ece_raw: float
    ece_adjusted: float
    policies: tuple[PolicyMetrics, ...]


def bayes_optimal_threshold(econ: EconomicsConfig) -> float:
    """Minimum posterior delay probability where expected avoided SLA penalty >= expedite cost."""
    denom = econ.sla_penalty_usd * econ.intervention_success_rate
    return float(min(1.0, max(0.0, econ.expedite_cost_usd / denom)))


def calibrate_threshold_for_precision(
    y_true: np.ndarray,
    probs: np.ndarray,
    target_precision: float,
) -> float:
    """Find the lowest threshold achieving at least target_precision on a reference batch."""
    for thr in np.linspace(0.05, 0.95, 181):
        preds = probs >= thr
        tp = int(np.sum(preds & (y_true == 1)))
        fp = int(np.sum(preds & (y_true == 0)))
        if tp + fp > 0 and (tp / (tp + fp)) >= target_precision:
            return float(round(thr, 4))
    return 0.95


def calibrate_threshold_for_recall(
    y_true: np.ndarray,
    probs: np.ndarray,
    target_recall: float,
) -> float:
    """Find the highest threshold achieving at least target_recall on a reference batch."""
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.50
    best_thr = 0.05
    for thr in np.linspace(0.05, 0.95, 181):
        preds = probs >= thr
        tp = int(np.sum(preds & (y_true == 1)))
        if (tp / n_pos) >= target_recall:
            best_thr = float(round(thr, 4))
    return best_thr


def evaluate_policy_on_batch(
    *,
    policy_name: str,
    batch: ShipmentBatch,
    decision_probs: np.ndarray,
    threshold: float,
    econ: EconomicsConfig,
    capacity_ranked: bool,
) -> PolicyMetrics:
    """Simulate day-by-day escalation queue, capacity cap, and operational cost."""
    y = batch.labels
    days = batch.day_ids
    unique_days = np.unique(days)

    worked_mask = np.zeros_like(y, dtype=bool)
    flagged_mask = decision_probs >= threshold
    overflow_dropped = 0

    for d in unique_days:
        day_idx = np.where((days == d) & flagged_mask)[0]
        if len(day_idx) <= econ.daily_triage_capacity:
            worked_mask[day_idx] = True
        else:
            overflow_dropped += len(day_idx) - econ.daily_triage_capacity
            if capacity_ranked:
                order = np.argsort(-decision_probs[day_idx])
                chosen = day_idx[order[: econ.daily_triage_capacity]]
            else:
                # Static FIFO queue without risk-prioritized ranking
                chosen = day_idx[: econ.daily_triage_capacity]
            worked_mask[chosen] = True

    escalated_total = int(np.sum(flagged_mask))
    worked_total = int(np.sum(worked_mask))
    tp = int(np.sum(worked_mask & (y == 1)))
    fp = int(np.sum(worked_mask & (y == 0)))
    fn = int(np.sum((~worked_mask) & (y == 1)))

    precision = (100.0 * tp / worked_total) if worked_total > 0 else 0.0
    total_pos = tp + fn
    recall = (100.0 * tp / total_pos) if total_pos > 0 else 0.0
    false_per_true = (fp / tp) if tp > 0 else float(fp)

    expedite_cost = worked_total * econ.expedite_cost_usd
    # Intervened true delays still fail (1 - success_rate) of the time
    unmitigated_delays = fn + tp * (1.0 - econ.intervention_success_rate)
    sla_penalty = unmitigated_delays * econ.sla_penalty_usd
    overflow_penalty = overflow_dropped * econ.overflow_handling_penalty_usd
    total_cost = expedite_cost + sla_penalty + overflow_penalty

    return PolicyMetrics(
        policy_name=policy_name,
        regime=batch.regime,
        base_rate_pct=round(batch.realized_delay_rate * 100.0, 2),
        roc_auc=round(compute_roc_auc(y, decision_probs), 4),
        threshold_used=round(threshold, 4),
        escalated_total=escalated_total,
        worked_total=worked_total,
        overflow_dropped=overflow_dropped,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision_pct=round(precision, 2),
        recall_pct=round(recall, 2),
        false_escalations_per_true=round(false_per_true, 2),
        expedite_cost_usd=round(expedite_cost, 2),
        sla_penalty_usd=round(sla_penalty, 2),
        overflow_penalty_usd=round(overflow_penalty, 2),
        total_cost_usd=round(total_cost, 2),
    )


def audit_seasonal_policies(
    policy: TriagePolicyConfig,
) -> tuple[DelayRiskModel, list[RegimeAuditResult]]:
    """Train delay model once on historical prior and audit all 4 policies across regimes."""
    train_batch, eval_batches = generate_seasonal_cycle(policy)
    model = DelayRiskModel(l2_reg=policy.model.l2_reg).fit(
        train_batch.features, train_batch.labels
    )

    # Calibrate static off-peak and peak thresholds on their respective raw score distributions
    by_name = {b.regime: b for b in eval_batches}
    offpeak_batch = by_name.get("off_peak", eval_batches[0])
    peak_batch = by_name.get("peak", eval_batches[-1])

    offpeak_raw = model.predict_proba(offpeak_batch.features)
    peak_raw = model.predict_proba(peak_batch.features)

    thr_static_050 = policy.model.static_default_threshold
    thr_offpeak_tuned = calibrate_threshold_for_precision(
        offpeak_batch.labels, offpeak_raw, policy.model.offpeak_precision_target
    )
    thr_peak_tuned = calibrate_threshold_for_recall(
        peak_batch.labels, peak_raw, policy.model.peak_recall_target
    )
    thr_bayes = bayes_optimal_threshold(policy.economics)

    results: list[RegimeAuditResult] = []
    for batch in eval_batches:
        raw_probs = model.predict_proba(batch.features)
        adj_probs = adjust_prior_probability(
            raw_probs, model.train_base_rate, batch.target_delay_rate
        )
        roc = compute_roc_auc(batch.labels, raw_probs)

        pols = (
            evaluate_policy_on_batch(
                policy_name="static_050",
                batch=batch,
                decision_probs=raw_probs,
                threshold=thr_static_050,
                econ=policy.economics,
                capacity_ranked=False,
            ),
            evaluate_policy_on_batch(
                policy_name="static_offpeak_tuned",
                batch=batch,
                decision_probs=raw_probs,
                threshold=thr_offpeak_tuned,
                econ=policy.economics,
                capacity_ranked=False,
            ),
            evaluate_policy_on_batch(
                policy_name="static_peak_tuned",
                batch=batch,
                decision_probs=raw_probs,
                threshold=thr_peak_tuned,
                econ=policy.economics,
                capacity_ranked=False,
            ),
            evaluate_policy_on_batch(
                policy_name="bayes_cost_capacity",
                batch=batch,
                decision_probs=adj_probs,
                threshold=thr_bayes,
                econ=policy.economics,
                capacity_ranked=True,
            ),
        )

        results.append(
            RegimeAuditResult(
                regime=batch.regime,
                label=batch.label,
                n_shipments=batch.n_shipments,
                realized_base_rate_pct=round(batch.realized_delay_rate * 100.0, 2),
                roc_auc=round(roc, 4),
                brier_raw=round(brier_score(batch.labels, raw_probs), 4),
                brier_adjusted=round(brier_score(batch.labels, adj_probs), 4),
                ece_raw=round(expected_calibration_error(batch.labels, raw_probs), 4),
                ece_adjusted=round(expected_calibration_error(batch.labels, adj_probs), 4),
                policies=pols,
            )
        )

    return model, results
