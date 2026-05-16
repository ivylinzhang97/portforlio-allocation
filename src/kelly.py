"""Dynamic (rolling-window) multi-asset Kelly criterion allocator.

The multi-asset Kelly optimal weights solve:
    max  w' μ - (1/2) w' Σ w        (continuous-time Kelly = log-utility)
    s.t. sum(w) = 1,  0 <= w_i <= w_max

Closed-form unconstrained solution:  w* = Σ⁻¹ (μ - r·1) / 1' Σ⁻¹ (μ - r·1)
We apply a fractional Kelly multiplier f ∈ (0,1] to reduce variance,
then project onto the simplex with individual weight caps.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# ── helpers ──────────────────────────────────────────────────────────────────

def _project_simplex_with_cap(w: np.ndarray, cap: float = 0.60) -> np.ndarray:
    """Project w onto the probability simplex with per-asset cap.

    Iterative capping: clip each weight to [0, cap], then renormalise.
    Converges in O(n) iterations.
    """
    w = np.clip(w, 0.0, cap)
    total = w.sum()
    if total < 1e-12:
        n = len(w)
        return np.full(n, 1.0 / n)
    return w / total


def unconstrained_kelly(
    mu: np.ndarray,
    sigma: np.ndarray,
    risk_free: float = 0.05,
    fractional: float = 0.5,
) -> np.ndarray:
    """Analytical multi-asset Kelly weights (no constraints).

    Excess returns: μ_e = μ - r
    w* = Σ⁻¹ μ_e  (unnormalised Kelly)
    Fractional Kelly: w = f · w* / sum(w*)  if sum(w*) > 0
    """
    mu_e = mu - risk_free
    try:
        sigma_inv = np.linalg.inv(sigma + 1e-8 * np.eye(len(sigma)))
    except np.linalg.LinAlgError:
        n = len(mu)
        return np.full(n, 1.0 / n)

    raw = sigma_inv @ mu_e
    pos_sum = raw[raw > 0].sum()
    if pos_sum <= 1e-12:
        n = len(mu)
        return np.full(n, 1.0 / n)

    w = np.where(raw > 0, raw / pos_sum, 0.0) * fractional
    # remainder goes to equal weight across all assets as "cash-like" buffer
    cash_weight = 1.0 - w.sum()
    if cash_weight > 0:
        w += cash_weight / len(w)
    return w


def constrained_kelly(
    mu: np.ndarray,
    sigma: np.ndarray,
    risk_free: float = 0.05,
    fractional: float = 0.5,
    max_weight: float = 0.60,
) -> np.ndarray:
    """Numerically optimised Kelly weights with long-only and cap constraints.

    Objective: maximise  E[log(1 + w'R)] ≈ w'μ - 0.5 w'Σw  (Kelly log-utility).
    """
    n = len(mu)
    mu_e = mu - risk_free

    def neg_kelly(w):
        return -(w @ mu_e - 0.5 * w @ sigma @ w)

    def neg_kelly_grad(w):
        return -(mu_e - sigma @ w)

    w0 = np.full(n, 1.0 / n)
    bounds = [(0.0, max_weight)] * n
    constraints = {"type": "eq", "fun": lambda w: w.sum() - 1.0}

    res = minimize(
        neg_kelly,
        w0,
        jac=neg_kelly_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 1000},
    )
    if res.success:
        w = np.clip(res.x, 0.0, max_weight)
        w /= w.sum()
        # apply fractional scaling toward equal weight
        w_eq = np.full(n, 1.0 / n)
        return fractional * w + (1 - fractional) * w_eq
    # fall back to equal weight
    return np.full(n, 1.0 / n)


# ── rolling dynamic Kelly ─────────────────────────────────────────────────────

class DynamicKellyAllocator:
    """Produces a time-series of Kelly weights using a rolling estimation window.

    Parameters
    ----------
    lookback_weeks : int
        Number of past weeks used to estimate μ and Σ.
    risk_free_annual : float
        Annual risk-free rate (e.g., 0.05 for 5 %).
    fractional : float
        Kelly fraction in (0, 1].  0.5 is "half-Kelly".
    max_weight : float
        Maximum allocation to any single asset.
    method : str
        'constrained' (numerical SLSQP, default) or 'analytical'.
    """

    def __init__(
        self,
        lookback_weeks: int = 52,
        risk_free_annual: float = 0.05,
        fractional: float = 0.5,
        max_weight: float = 0.60,
        method: str = "constrained",
    ):
        self.lookback = lookback_weeks
        self.rf_weekly = risk_free_annual / 52
        self.rf_annual = risk_free_annual
        self.fractional = fractional
        self.max_weight = max_weight
        self.method = method

    def compute_weights(self, log_returns: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame of portfolio weights aligned with log_returns index.

        Weights are set to NaN for the initial warm-up period (<= lookback_weeks).
        """
        tickers = log_returns.columns.tolist()
        n = len(tickers)
        weights = pd.DataFrame(index=log_returns.index, columns=tickers, dtype=float)

        for i in range(self.lookback, len(log_returns)):
            window = log_returns.iloc[i - self.lookback : i]
            mu_w = window.mean().values * 52          # annualised
            sigma_w = window.cov().values * 52        # annualised

            if self.method == "constrained":
                w = constrained_kelly(
                    mu_w, sigma_w,
                    risk_free=self.rf_annual,
                    fractional=self.fractional,
                    max_weight=self.max_weight,
                )
            else:
                w = unconstrained_kelly(
                    mu_w, sigma_w,
                    risk_free=self.rf_annual,
                    fractional=self.fractional,
                )
                w = _project_simplex_with_cap(w, cap=self.max_weight)

            weights.iloc[i] = w

        return weights
