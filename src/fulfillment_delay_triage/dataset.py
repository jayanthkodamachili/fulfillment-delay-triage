"""Deterministic fulfillment shipment dataset generator across base-rate regimes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import TriagePolicyConfig

FEATURE_NAMES: tuple[str, ...] = (
    "dwell_hours_z",
    "lane_congestion_z",
    "distance_km_z",
    "weather_risk_z",
    "split_load_flag",
)

# Shared structural feature weights across all seasonal regimes so class-conditional
# separability (ROC-AUC) remains invariant while delay prevalence swings from 2% to 18%.
TRUE_WEIGHTS = np.array([1.25, 1.05, 0.55, 0.90, 0.85], dtype=np.float64)


@dataclass(frozen=True)
class ShipmentBatch:
    regime: str
    label: str
    target_delay_rate: float
    features: np.ndarray
    labels: np.ndarray
    day_ids: np.ndarray

    @property
    def n_shipments(self) -> int:
        return int(self.labels.shape[0])

    @property
    def n_delayed(self) -> int:
        return int(np.sum(self.labels))

    @property
    def realized_delay_rate(self) -> float:
        if self.n_shipments == 0:
            return 0.0
        return float(np.mean(self.labels))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _solve_intercept(linear_term: np.ndarray, target_rate: float) -> float:
    """Solve for scalar intercept b such that mean(sigmoid(linear_term + b)) == target_rate."""
    lo, hi = -12.0, 12.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        mean_p = float(np.mean(_sigmoid(linear_term + mid)))
        if mean_p < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate_regime_batch(
    *,
    regime: str,
    label: str,
    target_delay_rate: float,
    n_days: int,
    shipments_per_day: int,
    seed: int,
) -> ShipmentBatch:
    """Generate a deterministic shipment batch for a single seasonal regime."""
    if not (0.0 < target_delay_rate < 1.0):
        raise ValueError("target_delay_rate must be in (0, 1)")
    n_total = n_days * shipments_per_day
    rng = np.random.default_rng(seed)

    dwell_z = rng.normal(0.0, 1.0, size=n_total)
    congestion_z = rng.normal(0.0, 1.0, size=n_total)
    distance_z = rng.normal(0.0, 1.0, size=n_total)
    weather_z = rng.normal(0.0, 1.0, size=n_total)
    split_load = rng.binomial(1, 0.25, size=n_total).astype(np.float64)

    features = np.column_stack([dwell_z, congestion_z, distance_z, weather_z, split_load])
    linear = features @ TRUE_WEIGHTS
    intercept = _solve_intercept(linear, target_delay_rate)
    probs = _sigmoid(linear + intercept)
    labels = rng.binomial(1, probs).astype(np.int64)
    day_ids = np.repeat(np.arange(n_days, dtype=np.int64), shipments_per_day)

    return ShipmentBatch(
        regime=regime,
        label=label,
        target_delay_rate=target_delay_rate,
        features=features,
        labels=labels,
        day_ids=day_ids,
    )


def generate_seasonal_cycle(
    policy: TriagePolicyConfig,
) -> tuple[ShipmentBatch, list[ShipmentBatch]]:
    """Generate training batch plus ordered seasonal regime evaluation batches."""
    train_days = max(1, policy.model.train_samples // policy.shipments_per_day)
    train_batch = generate_regime_batch(
        regime="train",
        label="Training (8%)",
        target_delay_rate=policy.model.train_base_rate,
        n_days=train_days,
        shipments_per_day=policy.shipments_per_day,
        seed=policy.seed,
    )

    eval_batches: list[ShipmentBatch] = []
    for idx, reg in enumerate(policy.regimes, start=1):
        batch = generate_regime_batch(
            regime=reg.name,
            label=reg.label,
            target_delay_rate=reg.target_delay_rate,
            n_days=policy.days_per_regime,
            shipments_per_day=policy.shipments_per_day,
            seed=policy.seed + idx * 101,
        )
        eval_batches.append(batch)

    return train_batch, eval_batches
