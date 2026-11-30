"""Pure NumPy/SciPy L2 logistic delay risk model, calibration, and metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata


def _sigmoid(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _logit(p: np.ndarray) -> np.ndarray:
    eps = 1e-12
    p_clip = np.clip(p, eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact ROC-AUC via the Mann-Whitney U rank statistic."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires at least one positive and one negative sample")
    ranks = rankdata(s)
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute mean squared probability error (Brier score)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute uniform-width Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        acc = float(np.mean(y[mask]))
        conf = float(np.mean(p[mask]))
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def adjust_prior_probability(
    probs: np.ndarray,
    source_prior: float,
    target_prior: float,
) -> np.ndarray:
    """Apply exact Bayes prior-odds shift from source_prior to target_prior."""
    if not (0.0 < source_prior < 1.0) or not (0.0 < target_prior < 1.0):
        raise ValueError("Priors must be strictly between 0 and 1")
    logits = _logit(np.asarray(probs, dtype=np.float64))
    target_odds = target_prior / (1.0 - target_prior)
    source_odds = source_prior / (1.0 - source_prior)
    log_odds_shift = np.log(target_odds / source_odds)
    return _sigmoid(logits + log_odds_shift)


def temperature_scale(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to logits (T < 1 overconfident, T > 1 underconfident)."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    logits = _logit(np.asarray(probs, dtype=np.float64))
    return _sigmoid(logits / temperature)


@dataclass
class DelayRiskModel:
    """L2-regularized logistic regression classifier for shipment delay risk."""

    l2_reg: float = 0.5
    weights: np.ndarray | None = None
    intercept: float = 0.0
    train_base_rate: float = 0.08

    def fit(self, x: np.ndarray, y: np.ndarray) -> DelayRiskModel:
        """Fit weights and intercept via L-BFGS-B minimizing L2-penalized log-loss."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_features = x_arr.shape
        self.train_base_rate = float(np.mean(y_arr))

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            z = x_arr @ w + b
            p = _sigmoid(z)
            eps = 1e-12
            nll = -np.mean(y_arr * np.log(p + eps) + (1.0 - y_arr) * np.log(1.0 - p + eps))
            reg = 0.5 * (self.l2_reg / n_samples) * float(np.dot(w, w))
            diff = (p - y_arr) / n_samples
            grad_w = x_arr.T @ diff + (self.l2_reg / n_samples) * w
            grad_b = float(np.sum(diff))
            return float(nll + reg), np.concatenate([grad_w, [grad_b]])

        init = np.zeros(n_features + 1, dtype=np.float64)
        res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B")
        self.weights = res.x[:-1].copy()
        self.intercept = float(res.x[-1])
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Predict raw delay probabilities under the training prior."""
        if self.weights is None:
            raise RuntimeError("DelayRiskModel must be fitted before calling predict_proba")
        x_arr = np.asarray(x, dtype=np.float64)
        return _sigmoid(x_arr @ self.weights + self.intercept)
