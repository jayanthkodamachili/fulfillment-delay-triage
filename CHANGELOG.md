# Changelog

All notable changes to `fulfillment-delay-triage` are documented in this file.

## [1.0.0] - 2026-12-23
### Added
- Flagship `README.md`, three architecture decision records (`ADR-001` through `ADR-003`), and machine-checked receipts (`docs/metrics.json`).
- Committed visual evidence: `docs/banner.svg`, `docs/architecture.svg`, `assets/social-preview.png` (1280x640), `docs/screenshots/triage_overview.png`, and offline CLI replay (`docs/video/demo.gif`, `docs/video/demo.mp4`).
- Zero-CDN interactive GitHub Pages explorer (`docs/index.html`) with live Bayes cutoff and base-rate simulator.

## [0.3.0] - 2026-12-23
### Added
- Machine-checked receipts pipeline (`tools/collect_metrics.py`, `tools/check_numbers.py`, `tools/check_repo_hygiene.py`) and multi-Python CI workflow (`.github/workflows/ci.yml`).

## [0.2.0] - 2026-12-22
### Added
- Full test suite (`77 tests`, `100.00% line coverage`) including 39 property-style invariant tests across base rates, capacity caps, and expedite costs.
- Three deterministic experiments (`exp1_roc_invariance_vs_false_escalations`, `exp2_policy_cost_and_capacity_audit`, `exp3_calibration_drift_sensitivity`) emitting verified JSON receipts.

## [0.1.0] - 2026-12-22
### Added
- Core pure-NumPy/SciPy L2 logistic delay classifier, Bayes prior-odds adjustment, capacity-ranked triage engine, production SQL rolling-prior feature view (`sql/fulfillment_features.sql`), and CLI.
