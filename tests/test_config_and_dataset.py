"""Tests for YAML policy validation and deterministic seasonal dataset generation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from fulfillment_delay_triage.config import load_policy
from fulfillment_delay_triage.dataset import (
    FEATURE_NAMES,
    ShipmentBatch,
    generate_regime_batch,
    generate_seasonal_cycle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = REPO_ROOT / "config" / "default_policy.yaml"


class TestConfigAndDataset(unittest.TestCase):
    def test_load_default_policy(self) -> None:
        pol = load_policy(DEFAULT_POLICY)
        self.assertEqual(pol.seed, 42)
        self.assertEqual(pol.shipments_per_day, 600)
        self.assertEqual(pol.days_per_regime, 30)
        self.assertEqual(len(pol.regimes), 3)
        self.assertEqual(pol.economics.daily_triage_capacity, 90)

    def test_policy_rejects_non_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.yaml"
            p.write_text("- item1\n- item2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(p)

    def test_policy_rejects_invalid_rate(self) -> None:
        raw = yaml.safe_load(DEFAULT_POLICY.read_text(encoding="utf-8"))
        raw["regimes"]["off_peak"]["target_delay_rate"] = 1.2
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.yaml"
            p.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(p)

    def test_policy_rejects_empty_regimes(self) -> None:
        raw = yaml.safe_load(DEFAULT_POLICY.read_text(encoding="utf-8"))
        raw["regimes"] = {}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.yaml"
            p.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(p)

    def test_policy_rejects_nonpositive_costs(self) -> None:
        raw = yaml.safe_load(DEFAULT_POLICY.read_text(encoding="utf-8"))
        raw["economics"]["expedite_cost_usd"] = 0.0
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.yaml"
            p.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(p)

    def test_policy_rejects_bad_success_rate(self) -> None:
        raw = yaml.safe_load(DEFAULT_POLICY.read_text(encoding="utf-8"))
        raw["economics"]["intervention_success_rate"] = 1.5
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.yaml"
            p.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(p)

    def test_policy_rejects_bad_capacity(self) -> None:
        raw = yaml.safe_load(DEFAULT_POLICY.read_text(encoding="utf-8"))
        raw["economics"]["daily_triage_capacity"] = 0
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.yaml"
            p.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(p)

    def test_policy_rejects_negative_l2(self) -> None:
        raw = yaml.safe_load(DEFAULT_POLICY.read_text(encoding="utf-8"))
        raw["model"]["l2_reg"] = -0.1
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.yaml"
            p.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(p)

    def test_policy_rejects_small_train_samples(self) -> None:
        raw = yaml.safe_load(DEFAULT_POLICY.read_text(encoding="utf-8"))
        raw["model"]["train_samples"] = 50
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.yaml"
            p.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(p)

    def test_policy_rejects_bad_days(self) -> None:
        raw = yaml.safe_load(DEFAULT_POLICY.read_text(encoding="utf-8"))
        raw["days_per_regime"] = 0
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.yaml"
            p.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(p)

    def test_generate_regime_batch_invalid_rate(self) -> None:
        with self.assertRaises(ValueError):
            generate_regime_batch(
                regime="bad",
                label="Bad",
                target_delay_rate=0.0,
                n_days=2,
                shipments_per_day=50,
                seed=1,
            )

    def test_generate_regime_batch_determinism(self) -> None:
        b1 = generate_regime_batch(
            regime="r1", label="R1", target_delay_rate=0.05, n_days=5, shipments_per_day=100, seed=7
        )
        b2 = generate_regime_batch(
            regime="r1", label="R1", target_delay_rate=0.05, n_days=5, shipments_per_day=100, seed=7
        )
        self.assertTrue(np.array_equal(b1.features, b2.features))
        self.assertTrue(np.array_equal(b1.labels, b2.labels))
        self.assertEqual(b1.features.shape, (500, len(FEATURE_NAMES)))

    def test_regime_rate_calibration_accuracy(self) -> None:
        for rate in (0.02, 0.08, 0.18):
            with self.subTest(rate=rate):
                b = generate_regime_batch(
                    regime="test",
                    label="Test",
                    target_delay_rate=rate,
                    n_days=20,
                    shipments_per_day=500,
                    seed=99,
                )
                self.assertAlmostEqual(b.realized_delay_rate, rate, delta=0.008)
                self.assertEqual(b.n_delayed, int(np.sum(b.labels)))

    def test_empty_shipment_batch_rate(self) -> None:
        b = ShipmentBatch(
            regime="empty",
            label="Empty",
            target_delay_rate=0.05,
            features=np.zeros((0, 5)),
            labels=np.zeros((0,), dtype=np.int64),
            day_ids=np.zeros((0,), dtype=np.int64),
        )
        self.assertEqual(b.n_shipments, 0)
        self.assertEqual(b.realized_delay_rate, 0.0)

    def test_generate_seasonal_cycle_shapes(self) -> None:
        pol = load_policy(DEFAULT_POLICY)
        train, evals = generate_seasonal_cycle(pol)
        self.assertEqual(train.n_shipments, 12000)
        self.assertEqual(len(evals), 3)
        for batch in evals:
            self.assertEqual(batch.n_shipments, pol.days_per_regime * pol.shipments_per_day)


if __name__ == "__main__":
    unittest.main()
