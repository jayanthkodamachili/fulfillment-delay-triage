"""Tests for DelayRiskModel, ROC-AUC, Brier, ECE, prior shift, and temperature scaling."""

from __future__ import annotations

import unittest

import numpy as np

from fulfillment_delay_triage.dataset import generate_regime_batch
from fulfillment_delay_triage.model import (
    DelayRiskModel,
    adjust_prior_probability,
    brier_score,
    compute_roc_auc,
    expected_calibration_error,
    temperature_scale,
)


class TestModelAndCalibration(unittest.TestCase):
    def test_roc_auc_perfect_and_inverse(self) -> None:
        y = np.array([0, 0, 0, 1, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        self.assertAlmostEqual(compute_roc_auc(y, s), 1.0, places=6)
        self.assertAlmostEqual(compute_roc_auc(y, 1.0 - s), 0.0, places=6)

    def test_roc_auc_ties_return_half(self) -> None:
        y = np.array([0, 0, 1, 1])
        s = np.array([0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(compute_roc_auc(y, s), 0.5, places=6)

    def test_roc_auc_requires_both_classes(self) -> None:
        with self.assertRaises(ValueError):
            compute_roc_auc(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
        with self.assertRaises(ValueError):
            compute_roc_auc(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3]))

    def test_roc_auc_invariant_to_monotone_transforms(self) -> None:
        b = generate_regime_batch(
            regime="r", label="R", target_delay_rate=0.08, n_days=5, shipments_per_day=200, seed=11
        )
        model = DelayRiskModel(l2_reg=0.5).fit(b.features, b.labels)
        p = model.predict_proba(b.features)
        roc_raw = compute_roc_auc(b.labels, p)
        roc_shifted = compute_roc_auc(b.labels, adjust_prior_probability(p, 0.08, 0.25))
        roc_temp = compute_roc_auc(b.labels, temperature_scale(p, 0.5))
        self.assertAlmostEqual(roc_raw, roc_shifted, places=6)
        self.assertAlmostEqual(roc_raw, roc_temp, places=6)

    def test_brier_score_bounds(self) -> None:
        y = np.array([0, 1, 0, 1])
        self.assertAlmostEqual(brier_score(y, y.astype(float)), 0.0, places=6)
        self.assertAlmostEqual(brier_score(y, 1.0 - y.astype(float)), 1.0, places=6)

    def test_ece_perfect_and_empty(self) -> None:
        self.assertEqual(expected_calibration_error(np.array([]), np.array([])), 0.0)
        y = np.array([0, 0, 1, 1])
        p = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(expected_calibration_error(y, p), 0.0, places=6)

    def test_adjust_prior_probability_identity_and_direction(self) -> None:
        p = np.array([0.05, 0.20, 0.50, 0.80])
        same = adjust_prior_probability(p, 0.08, 0.08)
        self.assertTrue(np.allclose(p, same, atol=1e-9))
        higher = adjust_prior_probability(p, 0.08, 0.20)
        lower = adjust_prior_probability(p, 0.08, 0.02)
        self.assertTrue(np.all(higher > p))
        self.assertTrue(np.all(lower < p))

    def test_adjust_prior_rejects_invalid_priors(self) -> None:
        with self.assertRaises(ValueError):
            adjust_prior_probability(np.array([0.5]), 0.0, 0.1)
        with self.assertRaises(ValueError):
            adjust_prior_probability(np.array([0.5]), 0.1, 1.0)

    def test_temperature_scale_behavior(self) -> None:
        p = np.array([0.2, 0.5, 0.8])
        self.assertTrue(np.allclose(temperature_scale(p, 1.0), p, atol=1e-9))
        sharp = temperature_scale(p, 0.5)
        soft = temperature_scale(p, 2.0)
        self.assertLess(sharp[0], p[0])
        self.assertGreater(sharp[2], p[2])
        self.assertGreater(soft[0], p[0])
        self.assertLess(soft[2], p[2])
        with self.assertRaises(ValueError):
            temperature_scale(p, 0.0)

    def test_unfitted_model_raises(self) -> None:
        m = DelayRiskModel()
        with self.assertRaises(RuntimeError):
            m.predict_proba(np.zeros((2, 5)))

    def test_fitted_model_recovers_positive_weights_and_strong_auc(self) -> None:
        b = generate_regime_batch(
            regime="tr",
            label="Tr",
            target_delay_rate=0.08,
            n_days=10,
            shipments_per_day=300,
            seed=5,
        )
        m = DelayRiskModel(l2_reg=0.5).fit(b.features, b.labels)
        assert m.weights is not None
        self.assertTrue(np.all(m.weights > 0.2))
        roc = compute_roc_auc(b.labels, m.predict_proba(b.features))
        self.assertGreater(roc, 0.85)


if __name__ == "__main__":
    unittest.main()
