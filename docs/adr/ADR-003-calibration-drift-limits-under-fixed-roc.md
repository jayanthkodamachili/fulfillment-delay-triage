# ADR-003: Calibration Drift Limits Under Fixed ROC-AUC

## Status
Accepted

## Context
Bayes cost-optimal thresholding relies on posterior probabilities being numerically calibrated, not merely rank-ordered. A model whose probabilities become overconfident (temperature `T < 1`) or underconfident (`T > 1`) after a feature pipeline change retains the exact same ROC-AUC because temperature scaling is strictly monotonic.

## Decision
We include Experiment 3 (`experiments/exp3_calibration_drift_sensitivity.py`) as a permanent, machine-checked boundary audit alongside our main policy benchmarks. On the shoulder regime (`8.25%` base rate), we sweep temperature scaling from `T = 0.50` to `T = 2.00` while holding ROC-AUC fixed at `0.8857`:
- At `T = 1.00` (calibrated, `ECE = 0.0055`), 30-day cost is `$240,706.00`.
- At `T = 0.50` (overconfident, `ECE = 0.0460`), the model under-escalates moderate risks, adding `+$14,748.00` in avoidable cost (`$255,454.00`).
- At `T = 2.00` (underconfident, `ECE = 0.0915`), the model over-escalates into the 90/day capacity ceiling, adding `+$49,475.00` in avoidable cost (`$290,181.00`).

## Consequences
- Teams deploying Bayes cost thresholding in production must monitor Brier score and ECE alongside ROC-AUC, and trigger recalibration (Platt scaling or isotonic regression) whenever ECE crosses operational guardrails.
- We also report honestly that in steady off-peak (`2.01%`), `static_050` (`$68,683.00`) edges out `bayes_cost_capacity` (`$69,078.00`) by `$395.00` (0.58%) because an unadjusted `0.50` cutoff trained on an 8% prior happens to sit near the Bayes optimal boundary at 2% prevalence.
