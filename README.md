<p align="center">
  <img src="docs/banner.svg" alt="fulfillment-delay-triage banner" width="100%">
</p>

<p align="center">
  <a href="https://github.com/jayanthkodamachili/fulfillment-delay-triage/actions/workflows/ci.yml"><img src="https://github.com/jayanthkodamachili/fulfillment-delay-triage/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://jayanthkodamachili.github.io/fulfillment-delay-triage/"><img src="https://img.shields.io/badge/Interactive_Explorer-GitHub_Pages-1f6feb" alt="Interactive Explorer"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Coverage-100.00%25-1f883d" alt="Coverage 100.00%">
  <img src="https://img.shields.io/badge/License-MIT-6e7781" alt="MIT License">
</p>

# fulfillment-delay-triage

**A binary shipment-delay classifier's ROC-AUC cannot tell an operations team how many false escalations they will chase per real late shipment when delay base rates swing from 2% off-peak to 18% peak.** ROC-AUC is mathematically invariant to class prevalence. A model that reports a steady **0.8716** to **0.8988** ROC-AUC across seasons still triggers a **13.32x** explosion in false escalations when a peak-tuned threshold is left running in off-peak: jumping from **1.07** to **14.25 false escalations** per true late shipment (`6.56%` escalation precision).

Conversely, locking an off-peak precision threshold into production causes peak-season recall to collapse to **3.17%**, missing 96.8% of late shipments when SLA penalties peak.

`fulfillment-delay-triage` decouples ranking skill from seasonal prevalence and fulfillment-center desk capacity. Across a 90-day seasonal cycle (`54,000` shipments, `90` escalations/day cap), exact Bayes prior-odds adjustment with risk-ranked daily capacity cuts total operational cost to **$823,435.00**, saving **$187,100.00** (**18.51%**) versus a static 0.50 cutoff (**$1,010,535.00**) and **$286,799.00** (**25.83%**) versus a static peak-tuned cutoff.

- **Interactive Explorer**: [jayanthkodamachili.github.io/fulfillment-delay-triage](https://jayanthkodamachili.github.io/fulfillment-delay-triage/) (zero-CDN static HTML + live Bayes cutoff simulator)
- **Verification**: `77 tests` passing at `100.00% line coverage`, with every figure below machine-checked against `docs/metrics.json`

---

## Experiment 1: Flat ROC-AUC vs. 13.32x False-Escalation Storm

Holding the trained model and peak-tuned cutoff (`0.065`) fixed while sweeping delay prevalence from 2% to 18%:

| Delay Base Rate | ROC-AUC | Precision (%) | Recall (%) | False Escalations / True Late (FP/TP) | Queue Overflow | 30-Day Cost ($) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.0% (Off-Peak) | **0.8988** | **6.56%** | 49.17% | **14.25** | 2,477 | $177,756.00 |
| 5.0% | 0.8977 | 16.00% | 48.43% | 5.25 | 2,391 | $245,821.00 |
| 8.0% (Shoulder) | 0.8821 | 23.85% | 44.23% | 3.19 | 2,276 | $328,532.00 |
| 12.0% | 0.8785 | 34.56% | 43.17% | 1.89 | 2,389 | $431,284.00 |
| 18.0% (Peak) | **0.8716** | 48.33% | 40.36% | **1.07** | 2,409 | $597,860.00 |

ROC-AUC moves by only `0.0272`, yet operations teams go from chasing `1.07` false alarms per real delay to chasing `14.25` false alarms per real delay.

---

## Experiment 2: 90-Day Seasonal Policy & Capacity Audit

Evaluating all four routing policies across 30 days of Off-Peak (2%), 30 days of Shoulder (8%), and 30 days of Peak (18%) with `$35` expedite cost, `$220` SLA penalty, `85%` intervention success rate, and a `90/day` ops desk cap:

| Policy | 90d Expedite Cost | 90d SLA Penalty | Queue Overflow | 90-Day Total Cost | Delta vs. Bayes+Cap |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bayes_cost_capacity` | $190,435.00 | $607,275.00 | 1,715 | **$823,435.00** | baseline |
| `static_050` | $48,825.00 | $961,710.00 | 0 | **$1,010,535.00** | +$187,100.00 (+22.7%) |
| `static_offpeak_tuned` | $13,055.00 | $1,070,194.00 | 0 | $1,083,249.00 | +$259,814.00 (+31.6%) |
| `static_peak_tuned` | $283,500.00 | $720,819.00 | 7,061 | $1,110,234.00 | +$286,799.00 (+34.8%) |

<p align="center">
  <img src="docs/screenshots/triage_overview.png" alt="ROC invariance vs false escalations and 90-day policy cost" width="100%">
</p>

### Honest Boundary Finding (Experiment 3: Calibration Drift)
Bayes cost thresholding (`p* = 0.1872`) requires calibrated probabilities, not just strong ROC-AUC. Sweeping logit temperature scaling on the Shoulder regime (`8.25%` base rate) leaves ROC-AUC strictly identical at `0.8857`, yet miscalibration degrades cost immediately:
- Calibrated (`T = 1.00`, `ECE = 0.0055`): `$240,706.00`
- Overconfident (`T = 0.50`, `ECE = 0.0460`): `$255,454.00` (`+$14,748.00` penalty from under-escalating)
- Underconfident (`T = 2.00`, `ECE = 0.0915`): `$290,181.00` (**+$49,475.00** penalty from saturating the daily queue)

Additionally, in steady Off-Peak (`2.01%`), `static_050` (`$68,683.00`) edges out `bayes_cost_capacity` (`$69,078.00`) by `$395.00` because an unadjusted `0.50` cutoff trained on an 8% prior happens to sit near the 2% Bayes optimal boundary; the advantage of `bayes_cost_capacity` materializes as soon as base rates shift into Shoulder and Peak.

---

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="fulfillment-delay-triage architecture" width="100%">
</p>

1. **SQL Feature & Rolling Prior View (`sql/fulfillment_features.sql`)**: Computes lane congestion, dwell hours, split-load indicators, and a rolling 7-day fulfillment-center delay prior (`rolling_7d_delay_prior`) without data leakage.
2. **Delay Risk & Bayes Prior-Odds Model (`src/fulfillment_delay_triage/model.py`)**: Pure-NumPy/SciPy L2-regularized logistic regression with exact Mann-Whitney ROC-AUC, Brier score, ECE, and log-odds prior adjustment.
3. **Capacity-Aware Triage Engine (`src/fulfillment_delay_triage/triage.py`)**: Simulates day-by-day escalation queues, FIFO vs. risk-ranked daily capacity caps, overflow penalties, and total operational cost.
4. **Machine-Checked Receipts (`tools/collect_metrics.py`, `tools/check_numbers.py`)**: Verifies every anchored metric in `README.md` against `docs/metrics.json` in CI.

---

## Terminal Replay

<p align="center">
  <img src="docs/video/demo.gif" alt="CLI seasonal triage audit replay" width="100%">
</p>

---

## Quickstart

Run the entire audit offline with Python 3.11+ (zero external API keys or network calls):

```bash
# 1. Run full verification pipeline (hygiene, lint, 77 tests, receipts)
make verify

# 2. Run the seasonal triage CLI audit
PYTHONPATH=src python3 -m fulfillment_delay_triage audit --config config/default_policy.yaml

# 3. Filter to a single regime in JSON format
PYTHONPATH=src python3 -m fulfillment_delay_triage audit --regime peak --json

# 4. Run all three experiments and rebuild visual evidence + GitHub Pages explorer
make experiments && make evidence
```

Or run inside Docker:

```bash
make docker-verify
```

---

## Decision Records

- [ADR-001: Bayes Prior-Odds Shift and Cost-Optimal Triage Threshold](docs/adr/ADR-001-bayes-prior-odds-and-cost-threshold.md)
- [ADR-002: Risk-Ranked Daily Operations Capacity Queue](docs/adr/ADR-002-risk-ranked-daily-ops-capacity-queue.md)
- [ADR-003: Calibration Drift Limits Under Fixed ROC-AUC](docs/adr/ADR-003-calibration-drift-limits-under-fixed-roc.md)

## License

MIT License. See [LICENSE](LICENSE).
