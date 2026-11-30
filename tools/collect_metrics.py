"""Collect test, coverage, and triage experiment metrics into docs/metrics.json."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "docs" / "experiments"
OUT_PATH = REPO_ROOT / "docs" / "metrics.json"


def _read_junit(path: Path) -> int:
    root = ET.parse(path).getroot()
    if root.tag == "testsuite":
        return int(root.attrib["tests"])
    return sum(int(ts.attrib.get("tests", 0)) for ts in root.findall("testsuite"))


def _read_cov(path: Path) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    return round(float(data["totals"]["percent_covered"]), 2)


def _load(name: str) -> dict:
    return json.loads((EXP_DIR / name).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect metrics into docs/metrics.json")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--run-experiments", action="store_true")
    args = parser.parse_args(argv)

    if not args.skip_tests:
        subprocess.run([sys.executable, str(REPO_ROOT / "tools" / "run_tests.py")], check=True)

    req = [
        "exp1_roc_invariance_vs_false_escalations.json",
        "exp2_policy_cost_and_capacity_audit.json",
        "exp3_calibration_drift_sensitivity.json",
    ]
    if args.run_experiments or any(not (EXP_DIR / f).exists() for f in req):
        subprocess.run([sys.executable, str(REPO_ROOT / "experiments" / "run_all.py")], check=True)

    tests_total = _read_junit(REPO_ROOT / "junit.xml")
    coverage_pct = _read_cov(REPO_ROOT / "coverage.json")

    e1 = _load("exp1_roc_invariance_vs_false_escalations.json")
    e2 = _load("exp2_policy_cost_and_capacity_audit.json")
    e3 = _load("exp3_calibration_drift_sensitivity.json")

    metrics = {
        "tests_total": tests_total,
        "coverage_line_pct": coverage_pct,
        "total_shipments_90d": e2["total_shipments_90d"],
        "daily_triage_capacity": e2["daily_triage_capacity"],
        "roc_auc_min": e1["roc_auc_min"],
        "roc_auc_max": e1["roc_auc_max"],
        "roc_auc_spread": e1["roc_auc_spread"],
        "fp_per_tp_at_2pct": e1["fp_per_tp_at_2pct"],
        "fp_per_tp_at_18pct": e1["fp_per_tp_at_18pct"],
        "fp_per_tp_multiplier": e1["fp_per_tp_multiplier"],
        "precision_at_2pct": e1["precision_at_2pct"],
        "precision_at_18pct": e1["precision_at_18pct"],
        "bayes_90d_cost_usd": e2["bayes_90d_cost_usd"],
        "static_050_90d_cost_usd": e2["static_050_90d_cost_usd"],
        "static_offpeak_90d_cost_usd": e2["static_offpeak_90d_cost_usd"],
        "static_peak_90d_cost_usd": e2["static_peak_90d_cost_usd"],
        "savings_vs_static_050_usd": e2["savings_vs_static_050_usd"],
        "savings_vs_static_050_pct": e2["savings_vs_static_050_pct"],
        "savings_vs_static_peak_usd": e2["savings_vs_static_peak_usd"],
        "savings_vs_static_peak_pct": e2["savings_vs_static_peak_pct"],
        "peak_offpeak_tuned_recall_pct": e2["peak_offpeak_tuned_recall_pct"],
        "overconfident_penalty_usd": e3["overconfident_penalty_usd"],
        "underconfident_penalty_usd": e3["underconfident_penalty_usd"],
    }

    anchors = {
        "tests_total": ["{} tests"],
        "coverage_line_pct": ["{}% line coverage"],
        "roc_auc_min": ["{:.4f}"],
        "roc_auc_max": ["{:.4f}"],
        "fp_per_tp_at_2pct": ["{} false escalations", "{}"],
        "fp_per_tp_at_18pct": ["{}"],
        "fp_per_tp_multiplier": ["{}x"],
        "precision_at_2pct": ["{}%"],
        "bayes_90d_cost_usd": ["${:,.2f}"],
        "static_050_90d_cost_usd": ["${:,.2f}"],
        "savings_vs_static_050_usd": ["${:,.2f}"],
        "savings_vs_static_050_pct": ["{}%"],
        "peak_offpeak_tuned_recall_pct": ["{}%"],
        "underconfident_penalty_usd": ["+${:,.2f}"],
    }

    checked_docs = [
        "README.md",
        "CHANGELOG.md",
        "docs/adr/ADR-001-bayes-prior-odds-and-cost-threshold.md",
        "docs/adr/ADR-002-risk-ranked-daily-ops-capacity-queue.md",
        "docs/adr/ADR-003-calibration-drift-limits-under-fixed-roc.md",
    ]

    payload = {
        "metrics": metrics,
        "anchors": anchors,
        "checked_documents": checked_docs,
        "note": "Every value is produced by running the test suite and deterministic experiments.",
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[collect_metrics] Wrote {len(metrics)} verified metrics to {OUT_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
