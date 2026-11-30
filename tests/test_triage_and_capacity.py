"""Tests for Bayes threshold, capacity-ranked queues, and seasonal triage policies."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from fulfillment_delay_triage.config import EconomicsConfig, load_policy
from fulfillment_delay_triage.dataset import ShipmentBatch
from fulfillment_delay_triage.triage import (
    audit_seasonal_policies,
    bayes_optimal_threshold,
    calibrate_threshold_for_precision,
    calibrate_threshold_for_recall,
    evaluate_policy_on_batch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = REPO_ROOT / "config" / "default_policy.yaml"


class TestTriageAndCapacity(unittest.TestCase):
    def test_bayes_optimal_threshold_formula(self) -> None:
        econ = EconomicsConfig(
            expedite_cost_usd=35.0,
            sla_penalty_usd=220.0,
            intervention_success_rate=0.85,
            daily_triage_capacity=90,
            overflow_handling_penalty_usd=15.0,
        )
        expected = 35.0 / (220.0 * 0.85)
        self.assertAlmostEqual(bayes_optimal_threshold(econ), expected, places=6)

    def test_calibrate_threshold_precision_and_recall_edge_cases(self) -> None:
        y = np.array([0, 0, 0, 0])
        p = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertEqual(calibrate_threshold_for_precision(y, p, 0.8), 0.95)
        self.assertEqual(calibrate_threshold_for_recall(y, p, 0.8), 0.50)

    def test_capacity_ranking_beats_fifo_under_overflow(self) -> None:
        # 10 shipments on day 0, capacity = 3; highest probs are true positives at the end
        probs = np.array([0.40, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.91, 0.92, 0.93])
        labels = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
        batch = ShipmentBatch(
            regime="cap",
            label="Cap",
            target_delay_rate=0.30,
            features=np.zeros((10, 5)),
            labels=labels,
            day_ids=np.zeros(10, dtype=np.int64),
        )
        econ = EconomicsConfig(
            expedite_cost_usd=35.0,
            sla_penalty_usd=220.0,
            intervention_success_rate=0.85,
            daily_triage_capacity=3,
            overflow_handling_penalty_usd=15.0,
        )
        fifo = evaluate_policy_on_batch(
            policy_name="fifo",
            batch=batch,
            decision_probs=probs,
            threshold=0.35,
            econ=econ,
            capacity_ranked=False,
        )
        ranked = evaluate_policy_on_batch(
            policy_name="ranked",
            batch=batch,
            decision_probs=probs,
            threshold=0.35,
            econ=econ,
            capacity_ranked=True,
        )
        self.assertEqual(fifo.overflow_dropped, 7)
        self.assertEqual(ranked.overflow_dropped, 7)
        self.assertEqual(fifo.true_positives, 0)
        self.assertEqual(ranked.true_positives, 3)
        self.assertLess(ranked.total_cost_usd, fifo.total_cost_usd)

    def test_zero_escalations_metrics_safe(self) -> None:
        probs = np.array([0.05, 0.10, 0.15, 0.20])
        labels = np.array([0, 0, 1, 1], dtype=np.int64)
        batch = ShipmentBatch(
            regime="z",
            label="Z",
            target_delay_rate=0.5,
            features=np.zeros((4, 5)),
            labels=labels,
            day_ids=np.zeros(4, dtype=np.int64),
        )
        econ = EconomicsConfig(35.0, 220.0, 0.85, 10, 15.0)
        pm = evaluate_policy_on_batch(
            policy_name="none",
            batch=batch,
            decision_probs=probs,
            threshold=0.99,
            econ=econ,
            capacity_ranked=True,
        )
        self.assertEqual(pm.worked_total, 0)
        self.assertEqual(pm.precision_pct, 0.0)
        self.assertEqual(pm.recall_pct, 0.0)
        self.assertEqual(pm.expedite_cost_usd, 0.0)

    def test_seasonal_audit_bayes_saves_90d_cost_and_improves_brier(self) -> None:
        pol = load_policy(DEFAULT_POLICY)
        _, results = audit_seasonal_policies(pol)
        self.assertEqual(len(results), 3)

        totals: dict[str, float] = {}
        for reg in results:
            self.assertGreater(reg.roc_auc, 0.85)
            # Prior adjustment improves Brier score when regime != training prior (0.08)
            if reg.regime in ("off_peak", "peak"):
                self.assertLess(reg.brier_adjusted, reg.brier_raw)
            for pm in reg.policies:
                totals[pm.policy_name] = totals.get(pm.policy_name, 0.0) + pm.total_cost_usd

        self.assertLess(totals["bayes_cost_capacity"], totals["static_050"])
        self.assertLess(totals["bayes_cost_capacity"], totals["static_offpeak_tuned"])
        self.assertLess(totals["bayes_cost_capacity"], totals["static_peak_tuned"])

    def test_static_peak_tuned_causes_offpeak_false_escalation_storm(self) -> None:
        pol = load_policy(DEFAULT_POLICY)
        _, results = audit_seasonal_policies(pol)
        offpeak = next(r for r in results if r.regime == "off_peak")
        peak_tuned = next(p for p in offpeak.policies if p.policy_name == "static_peak_tuned")
        self.assertGreater(peak_tuned.false_escalations_per_true, 10.0)
        self.assertLess(peak_tuned.precision_pct, 10.0)

    def test_static_offpeak_tuned_collapses_peak_recall(self) -> None:
        pol = load_policy(DEFAULT_POLICY)
        _, results = audit_seasonal_policies(pol)
        peak = next(r for r in results if r.regime == "peak")
        off_tuned = next(p for p in peak.policies if p.policy_name == "static_offpeak_tuned")
        self.assertLess(off_tuned.recall_pct, 10.0)


if __name__ == "__main__":
    unittest.main()
