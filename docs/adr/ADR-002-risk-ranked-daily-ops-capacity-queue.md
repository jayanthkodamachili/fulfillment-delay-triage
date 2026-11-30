# ADR-002: Risk-Ranked Daily Operations Capacity Queue

## Status
Accepted

## Context
Real fulfillment centers do not have unbounded expedite bandwidth. Even when a shipment has positive expected value from expediting (`p_delay >= p*`), a carrier desk or dock team can only process a fixed number of escalations per day (`daily_triage_capacity = 90` in `config/default_policy.yaml`). Static threshold alerts fed into a FIFO ticket queue fill the daily desk with borderline alerts (e.g., `p = 0.19`) while dropping high-certainty delays (`p = 0.85`) arriving later in the shift.

## Decision
We model the daily operations queue explicitly inside `src/fulfillment_delay_triage/triage.py`:
- Static baselines (`static_050`, `static_offpeak_tuned`, `static_peak_tuned`) process flagged alerts in FIFO arrival order up to `daily_triage_capacity`, charging an explicit `overflow_handling_penalty_usd` (`$15/ticket`) for unworked overflow and full SLA penalties for dropped true delays.
- `bayes_cost_capacity` filters to positive-EV alerts (`p_adj >= p*`) and ranks each day's candidates in descending order of posterior delay probability before applying the `90/day` cap.

## Consequences
- During peak season (`18.07%` realized delay rate), risk-ranked capacity captures `52.95%` recall at `63.78%` precision (`0.57` FP/TP), cutting peak-season cost to `$513,651.00` versus `$601,762.00` for FIFO `static_peak_tuned` and `$658,740.00` for `static_050`.
- Capacity-constrained ranking assumes alerts can be batched at dispatch wave cutoffs (e.g., hourly or shift-start wave triage) rather than strict one-at-a-time streaming.
