# ADR-001: Bayes Prior-Odds Shift and Cost-Optimal Triage Threshold

## Status
Accepted

## Context
Fulfillment delay classifiers are typically trained on a pooled multi-month historical window (e.g., an 8% average delay rate) and evaluated with ROC-AUC. When deployed across seasonal demand cycles where the true delay base rate swings from 2% off-peak to 18% peak, static probability thresholds fail in both directions:
- A peak-tuned recall threshold triggers `14.25` false escalations per true late shipment in off-peak (`6.56%` precision), flooding ops queues and wasting expedite spend.
- An off-peak precision threshold collapses to `3.17%` recall during peak, missing nearly all late shipments and incurring severe SLA penalties.

## Decision
We decouple ranking skill from seasonal prevalence using two explicit mathematical steps:
1. **Exact Bayes Prior-Odds Adjustment**: Convert raw model probabilities trained under prior $\pi_0$ to the current regime prior $\pi_t$ (estimated via the rolling 7-day SQL window in `sql/fulfillment_features.sql`) by adding $\ln\left(\frac{\pi_t / (1-\pi_t)}{\pi_0 / (1-\pi_0)}\right)$ in log-odds space.
2. **Bayes Cost-Optimal Cutoff**: Escalate a shipment only when its adjusted posterior delay probability meets or exceeds $p^* = \frac{c_{\text{expedite}}}{s_{\text{intervention}} \cdot P_{\text{SLA}}}$, where $c_{\text{expedite}} = \$35$, $P_{\text{SLA}} = \$220$, and $s_{\text{intervention}} = 0.85$ (`p* = 0.1872`).

## Consequences
- Over a 90-day seasonal cycle (`54,000` shipments), `bayes_cost_capacity` reduces total operational cost to `$823,435.00`, saving `$187,100.00` (`18.51%`) versus `static_050` (`$1,010,535.00`) and `$286,799.00` (`25.83%`) versus `static_peak_tuned`.
- Prior-odds adjustment strictly preserves ROC-AUC while improving Brier score and Expected Calibration Error (ECE) whenever $\pi_t \neq \pi_0$.
- Accuracy of the cutoff still depends on the base model being well-calibrated under its training prior (addressed in ADR-003).
