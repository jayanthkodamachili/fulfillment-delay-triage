"""Base-rate and capacity-aware shipment delay triage auditing."""

from .config import EconomicsConfig, ModelConfig, RegimeConfig, TriagePolicyConfig, load_policy
from .dataset import ShipmentBatch, generate_regime_batch, generate_seasonal_cycle
from .model import (
    DelayRiskModel,
    adjust_prior_probability,
    brier_score,
    compute_roc_auc,
    expected_calibration_error,
    temperature_scale,
)
from .triage import (
    PolicyMetrics,
    RegimeAuditResult,
    audit_seasonal_policies,
    bayes_optimal_threshold,
    evaluate_policy_on_batch,
)

__version__ = "1.0.0"

__all__ = [
    "DelayRiskModel",
    "EconomicsConfig",
    "ModelConfig",
    "PolicyMetrics",
    "RegimeAuditResult",
    "RegimeConfig",
    "ShipmentBatch",
    "TriagePolicyConfig",
    "adjust_prior_probability",
    "audit_seasonal_policies",
    "bayes_optimal_threshold",
    "brier_score",
    "compute_roc_auc",
    "evaluate_policy_on_batch",
    "expected_calibration_error",
    "generate_regime_batch",
    "generate_seasonal_cycle",
    "load_policy",
    "temperature_scale",
]
