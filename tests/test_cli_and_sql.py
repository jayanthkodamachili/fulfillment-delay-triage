"""Tests for CLI commands, JSON output, SQL feature view, and parametric sweeps."""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import unittest
from pathlib import Path

from fulfillment_delay_triage.cli import main as cli_main
from fulfillment_delay_triage.dataset import generate_regime_batch
from fulfillment_delay_triage.model import DelayRiskModel, adjust_prior_probability, compute_roc_auc

REPO_ROOT = Path(__file__).resolve().parents[1]
SQL_PATH = REPO_ROOT / "sql" / "fulfillment_features.sql"


class TestCliAndSql(unittest.TestCase):
    def test_cli_audit_table_output(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["audit", "--config", str(REPO_ROOT / "config" / "default_policy.yaml")])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Fulfillment Delay Triage Audit", out)
        self.assertIn("bayes_cost_capacity", out)
        self.assertIn("off_peak", out)
        self.assertIn("peak", out)

    def test_cli_audit_json_single_regime(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "audit",
                    "--config",
                    str(REPO_ROOT / "config" / "default_policy.yaml"),
                    "--regime",
                    "peak",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["regime"], "peak")
        self.assertEqual(len(parsed[0]["policies"]), 4)

    def test_cli_unknown_regime_returns_2(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cli_main(
                [
                    "audit",
                    "--config",
                    str(REPO_ROOT / "config" / "default_policy.yaml"),
                    "--regime",
                    "nonexistent",
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("Unknown regime", err.getvalue())

    def test_sql_feature_view_executes_in_sqlite(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.executescript(SQL_PATH.read_text(encoding="utf-8"))
        rows = [
            (1, "2026-11-01", "off_peak", "FC1", "C1", 2.1, 0.3, 400.0, 0.1, 0, 0),
            (2, "2026-11-01", "off_peak", "FC1", "C1", 5.5, 0.8, 900.0, 0.9, 1, 1),
            (3, "2026-11-02", "off_peak", "FC1", "C1", 1.8, 0.2, 350.0, 0.2, 0, 0),
        ]
        conn.executemany(
            "INSERT INTO fact_fulfillment_shipments VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows
        )
        res = conn.execute(
            "SELECT shipment_id, rolling_7d_delay_prior FROM vw_shipment_triage_features "
            "ORDER BY shipment_id"
        ).fetchall()
        self.assertEqual(len(res), 3)
        # Day 1 falls back to default 0.08; Day 2 sees Day 1's 0.50 rolling prior
        self.assertAlmostEqual(res[0][1], 0.08, places=4)
        self.assertAlmostEqual(res[2][1], 0.50, places=4)
        conn.close()

    def test_parametric_prior_shift_monotonicity_grid(self) -> None:
        b = generate_regime_batch(
            regime="tr", label="Tr", target_delay_rate=0.08, n_days=4, shipments_per_day=200, seed=3
        )
        m = DelayRiskModel(l2_reg=0.5).fit(b.features, b.labels)
        p = m.predict_proba(b.features)
        prev_mean = 0.0
        for rate in (0.02, 0.05, 0.08, 0.12, 0.18, 0.25):
            with self.subTest(rate=rate):
                adj = adjust_prior_probability(p, 0.08, rate)
                self.assertGreater(float(adj.mean()), prev_mean)
                prev_mean = float(adj.mean())
                self.assertGreater(compute_roc_auc(b.labels, adj), 0.80)


if __name__ == "__main__":
    unittest.main()
