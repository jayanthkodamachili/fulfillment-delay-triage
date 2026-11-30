"""Property-style invariant tests across economics, capacity caps, and base rates."""

from __future__ import annotations

import unittest

import numpy as np

from fulfillment_delay_triage.config import EconomicsConfig
from fulfillment_delay_triage.dataset import generate_regime_batch
from fulfillment_delay_triage.model import (
    DelayRiskModel,
    adjust_prior_probability,
    expected_calibration_error,
    temperature_scale,
)
from fulfillment_delay_triage.triage import bayes_optimal_threshold, evaluate_policy_on_batch


def _make_invariant_test(rate: float, cap: int, expedite: float) -> object:
    def _test(self: unittest.TestCase) -> None:
        batch = generate_regime_batch(
            regime=f"r_{int(rate * 100)}",
            label="Test",
            target_delay_rate=rate,
            n_days=4,
            shipments_per_day=120,
            seed=100 + cap + int(rate * 1000),
        )
        m = DelayRiskModel(l2_reg=0.5).fit(batch.features, batch.labels)
        probs = m.predict_proba(batch.features)
        econ = EconomicsConfig(
            expedite_cost_usd=expedite,
            sla_penalty_usd=220.0,
            intervention_success_rate=0.85,
            daily_triage_capacity=cap,
            overflow_handling_penalty_usd=15.0,
        )
        thr = bayes_optimal_threshold(econ)
        pm = evaluate_policy_on_batch(
            policy_name="bayes",
            batch=batch,
            decision_probs=probs,
            threshold=thr,
            econ=econ,
            capacity_ranked=True,
        )
        self.assertLessEqual(pm.worked_total, cap * 4)
        self.assertEqual(pm.worked_total + pm.overflow_dropped, pm.escalated_total)
        self.assertEqual(pm.true_positives + pm.false_positives, pm.worked_total)
        self.assertEqual(pm.true_positives + pm.false_negatives, batch.n_delayed)
        expected_total = round(
            pm.expedite_cost_usd + pm.sla_penalty_usd + pm.overflow_penalty_usd, 2
        )
        self.assertAlmostEqual(pm.total_cost_usd, expected_total, places=2)
        self.assertGreaterEqual(pm.precision_pct, 0.0)
        self.assertLessEqual(pm.precision_pct, 100.0)
        self.assertGreaterEqual(pm.recall_pct, 0.0)
        self.assertLessEqual(pm.recall_pct, 100.0)

    return _test


class TestPropertyInvariants(unittest.TestCase):
    def test_prior_shift_is_exact_inverse(self) -> None:
        p = np.linspace(0.02, 0.98, 25)
        for src, dst in [(0.08, 0.02), (0.08, 0.18), (0.02, 0.25), (0.18, 0.03)]:
            shifted = adjust_prior_probability(p, src, dst)
            recovered = adjust_prior_probability(shifted, dst, src)
            self.assertTrue(np.allclose(p, recovered, atol=1e-9))

    def test_temperature_scaling_is_exact_inverse(self) -> None:
        p = np.linspace(0.05, 0.95, 20)
        for temp in (0.5, 0.75, 1.5, 2.0):
            scaled = temperature_scale(p, temp)
            recovered = temperature_scale(scaled, 1.0 / temp)
            self.assertTrue(np.allclose(p, recovered, atol=1e-9))

    def test_ece_bounded_between_zero_and_one(self) -> None:
        rng = np.random.default_rng(7)
        y = rng.binomial(1, 0.1, size=500)
        p = rng.uniform(0.0, 1.0, size=500)
        ece = expected_calibration_error(y, p, n_bins=10)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)


# Generate 36 deterministic property tests across (rate x capacity x expedite cost)
for _r in (0.02, 0.08, 0.18):
    for _c in (10, 30, 60, 120):
        for _e in (20.0, 35.0, 60.0):
            _name = f"test_invariant_r{int(_r * 100)}_c{_c}_e{int(_e)}"
            setattr(TestPropertyInvariants, _name, _make_invariant_test(_r, _c, _e))


if __name__ == "__main__":
    unittest.main()
