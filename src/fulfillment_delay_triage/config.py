"""Typed configuration loader for fulfillment-delay-triage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RegimeConfig:
    name: str
    target_delay_rate: float
    label: str


@dataclass(frozen=True)
class EconomicsConfig:
    expedite_cost_usd: float
    sla_penalty_usd: float
    intervention_success_rate: float
    daily_triage_capacity: int
    overflow_handling_penalty_usd: float


@dataclass(frozen=True)
class ModelConfig:
    l2_reg: float
    train_base_rate: float
    train_samples: int
    static_default_threshold: float
    offpeak_precision_target: float
    peak_recall_target: float


@dataclass(frozen=True)
class TriagePolicyConfig:
    seed: int
    shipments_per_day: int
    days_per_regime: int
    regimes: tuple[RegimeConfig, ...]
    economics: EconomicsConfig
    model: ModelConfig


def load_policy(path: str | Path) -> TriagePolicyConfig:
    """Load and validate triage policy YAML."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Policy YAML must deserialize to a mapping")

    regimes: list[RegimeConfig] = []
    for name, item in raw["regimes"].items():
        rate = float(item["target_delay_rate"])
        if not (0.0 < rate < 1.0):
            raise ValueError(f"target_delay_rate for {name} must be in (0, 1)")
        regimes.append(
            RegimeConfig(
                name=str(name),
                target_delay_rate=rate,
                label=str(item["label"]),
            )
        )
    if not regimes:
        raise ValueError("At least one regime must be configured")

    econ_raw = raw["economics"]
    econ = EconomicsConfig(
        expedite_cost_usd=float(econ_raw["expedite_cost_usd"]),
        sla_penalty_usd=float(econ_raw["sla_penalty_usd"]),
        intervention_success_rate=float(econ_raw["intervention_success_rate"]),
        daily_triage_capacity=int(econ_raw["daily_triage_capacity"]),
        overflow_handling_penalty_usd=float(econ_raw["overflow_handling_penalty_usd"]),
    )
    if econ.expedite_cost_usd <= 0 or econ.sla_penalty_usd <= 0:
        raise ValueError("Costs and penalties must be positive")
    if not (0.0 < econ.intervention_success_rate <= 1.0):
        raise ValueError("intervention_success_rate must be in (0, 1]")
    if econ.daily_triage_capacity <= 0:
        raise ValueError("daily_triage_capacity must be positive")

    m_raw = raw["model"]
    model_cfg = ModelConfig(
        l2_reg=float(m_raw["l2_reg"]),
        train_base_rate=float(m_raw["train_base_rate"]),
        train_samples=int(m_raw["train_samples"]),
        static_default_threshold=float(m_raw["static_default_threshold"]),
        offpeak_precision_target=float(m_raw["offpeak_precision_target"]),
        peak_recall_target=float(m_raw["peak_recall_target"]),
    )
    if model_cfg.l2_reg < 0:
        raise ValueError("l2_reg must be non-negative")
    if model_cfg.train_samples < 200:
        raise ValueError("train_samples must be at least 200")

    shipments_per_day = int(raw["shipments_per_day"])
    days_per_regime = int(raw["days_per_regime"])
    if shipments_per_day <= 0 or days_per_regime <= 0:
        raise ValueError("shipments_per_day and days_per_regime must be positive")

    return TriagePolicyConfig(
        seed=int(raw["seed"]),
        shipments_per_day=shipments_per_day,
        days_per_regime=days_per_regime,
        regimes=tuple(regimes),
        economics=econ,
        model=model_cfg,
    )
