"""Back-history retro test suite.

Validates the dynamic Kelly strategy with:
  1. Sub-period analysis (calendar-year & regime slices)
  2. Walk-forward parameter sensitivity (Kelly fraction × lookback window)
  3. Lookahead-bias sanity check (compare to deliberately leaky variant)
  4. Bootstrap robustness test (resample weeks with replacement)
  5. Worst-case rolling-window stress test
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional

from .kelly import DynamicKellyAllocator
from .simulation import simulate_portfolio, simulate_equal_weight, simulate_buy_and_hold
from .metrics import cagr, sharpe_ratio, max_drawdown, total_return, annualised_volatility


# ── 1. Sub-period analysis ────────────────────────────────────────────────────

def subperiod_analysis(
    prices: pd.DataFrame,
    log_returns: pd.DataFrame,
    initial_capital: float = 1_000_000.0,
    risk_free_annual: float = 0.05,
    kelly_fraction: float = 0.5,
    lookback: int = 52,
    max_weight: float = 0.60,
) -> pd.DataFrame:
    """Run the strategy on rolling calendar-year sub-periods.

    Each sub-period uses the prior full year's data to bootstrap weights,
    then evaluates performance over the next calendar year.
    """
    allocator = DynamicKellyAllocator(
        lookback_weeks=lookback,
        risk_free_annual=risk_free_annual,
        fractional=kelly_fraction,
        max_weight=max_weight,
    )
    weights = allocator.compute_weights(log_returns)
    valid_weights = weights.dropna()

    sim_prices = prices.loc[valid_weights.index[0]:]
    kelly = simulate_portfolio(sim_prices, valid_weights, initial_capital)["portfolio_value"]
    ew    = simulate_equal_weight(sim_prices, initial_capital)["portfolio_value"]
    bh    = simulate_buy_and_hold(sim_prices, initial_capital)["portfolio_value"]

    years = sorted(set(sim_prices.index.year))
    rows = []
    for y in years:
        mask = pd.Series(sim_prices.index.year == y, index=sim_prices.index)
        if mask.sum() < 4:                      # need at least a month
            continue

        def slice_metrics(series, label):
            sub = series[mask]
            if len(sub) < 2:
                return None
            return {
                "Year": y,
                "Strategy": label,
                "Start $": f"${sub.iloc[0]:,.0f}",
                "End $":   f"${sub.iloc[-1]:,.0f}",
                "Return":  f"{(sub.iloc[-1]/sub.iloc[0]-1):.1%}",
                "Vol":     f"{annualised_volatility(sub):.1%}",
                "Sharpe":  f"{sharpe_ratio(sub, risk_free_annual):.2f}",
                "MaxDD":   f"{max_drawdown(sub):.1%}",
            }

        for r in (slice_metrics(kelly, "Kelly"),
                  slice_metrics(ew, "EqualW"),
                  slice_metrics(bh, "B&H")):
            if r is not None:
                rows.append(r)

    return pd.DataFrame(rows)


# ── 2. Parameter sensitivity grid ─────────────────────────────────────────────

def parameter_sensitivity(
    prices: pd.DataFrame,
    log_returns: pd.DataFrame,
    initial_capital: float = 1_000_000.0,
    risk_free_annual: float = 0.05,
    kelly_fractions: tuple = (0.25, 0.50, 0.75, 1.00),
    lookbacks: tuple = (26, 52, 78, 104),
    max_weight: float = 0.60,
) -> pd.DataFrame:
    """Grid-search Kelly fraction × lookback window.  Returns a long-format DataFrame."""
    rows = []
    for f in kelly_fractions:
        for lb in lookbacks:
            allocator = DynamicKellyAllocator(
                lookback_weeks=lb,
                risk_free_annual=risk_free_annual,
                fractional=f,
                max_weight=max_weight,
            )
            weights = allocator.compute_weights(log_returns).dropna()
            if len(weights) < 10:
                continue
            sim_prices = prices.loc[weights.index[0]:]
            pv = simulate_portfolio(sim_prices, weights, initial_capital)["portfolio_value"]
            rows.append({
                "Kelly Fraction": f,
                "Lookback (wks)": lb,
                "Final $":        pv.iloc[-1],
                "CAGR":           cagr(pv),
                "Volatility":     annualised_volatility(pv),
                "Sharpe":         sharpe_ratio(pv, risk_free_annual),
                "MaxDD":          max_drawdown(pv),
            })
    return pd.DataFrame(rows)


# ── 3. Lookahead-bias sanity check ────────────────────────────────────────────

def _leaky_kelly_weights(
    log_returns: pd.DataFrame,
    lookback: int,
    fractional: float,
    max_weight: float,
    risk_free_annual: float,
) -> pd.DataFrame:
    """Deliberately leak future info: estimate μ,Σ from a window CENTRED on
    the current week (i.e., uses some future returns). Should outperform
    the proper causal Kelly — if it doesn't, our causal version has a bug.
    """
    from .kelly import constrained_kelly
    tickers = log_returns.columns.tolist()
    weights = pd.DataFrame(index=log_returns.index, columns=tickers, dtype=float)
    half = lookback // 2

    for i in range(half, len(log_returns) - half):
        window = log_returns.iloc[i - half : i + half]   # includes future!
        mu = window.mean().values * 52
        sigma = window.cov().values * 52
        w = constrained_kelly(mu, sigma, risk_free=risk_free_annual,
                              fractional=fractional, max_weight=max_weight)
        weights.iloc[i] = w
    return weights


def lookahead_bias_check(
    prices: pd.DataFrame,
    log_returns: pd.DataFrame,
    initial_capital: float = 1_000_000.0,
    risk_free_annual: float = 0.05,
    kelly_fraction: float = 0.5,
    lookback: int = 52,
    max_weight: float = 0.60,
) -> dict:
    """Compare causal Kelly to a deliberately leaky variant.

    Expectation: leaky version should noticeably outperform — if returns
    are nearly identical, the 'causal' version is silently leaking too.
    """
    # causal
    causal_w = DynamicKellyAllocator(
        lookback_weeks=lookback, risk_free_annual=risk_free_annual,
        fractional=kelly_fraction, max_weight=max_weight,
    ).compute_weights(log_returns).dropna()

    # leaky
    leaky_w = _leaky_kelly_weights(
        log_returns, lookback, kelly_fraction, max_weight, risk_free_annual
    ).dropna()

    # align to common date range
    common_start = max(causal_w.index[0], leaky_w.index[0])
    common_end   = min(causal_w.index[-1], leaky_w.index[-1])
    causal_w = causal_w.loc[common_start:common_end]
    leaky_w  = leaky_w.loc[common_start:common_end]
    sim_prices = prices.loc[common_start:common_end]

    causal_pv = simulate_portfolio(sim_prices, causal_w, initial_capital)["portfolio_value"]
    leaky_pv  = simulate_portfolio(sim_prices, leaky_w,  initial_capital)["portfolio_value"]

    return {
        "causal_final": causal_pv.iloc[-1],
        "causal_cagr":  cagr(causal_pv),
        "causal_sharpe": sharpe_ratio(causal_pv, risk_free_annual),
        "leaky_final": leaky_pv.iloc[-1],
        "leaky_cagr":  cagr(leaky_pv),
        "leaky_sharpe": sharpe_ratio(leaky_pv, risk_free_annual),
        "leak_advantage_pct": (leaky_pv.iloc[-1] / causal_pv.iloc[-1] - 1),
        "passed": leaky_pv.iloc[-1] > causal_pv.iloc[-1],
    }


# ── 4. Bootstrap robustness test ──────────────────────────────────────────────

def bootstrap_robustness(
    prices: pd.DataFrame,
    log_returns: pd.DataFrame,
    n_trials: int = 200,
    initial_capital: float = 1_000_000.0,
    risk_free_annual: float = 0.05,
    kelly_fraction: float = 0.5,
    lookback: int = 52,
    max_weight: float = 0.60,
    block_size: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Stationary block-bootstrap on weekly returns; reconstruct synthetic
    price paths and run the Kelly strategy on each.  Reports the distribution
    of outcomes vs equal-weight benchmark.
    """
    rng = np.random.default_rng(seed)
    n_weeks = len(log_returns)
    tickers = log_returns.columns.tolist()
    first_price = prices.iloc[0].values

    results = []
    for trial in range(n_trials):
        # block-bootstrap indices
        idx = []
        while len(idx) < n_weeks:
            start = rng.integers(0, n_weeks - block_size + 1)
            idx.extend(range(start, start + block_size))
        idx = idx[:n_weeks]

        sampled_returns = log_returns.iloc[idx].reset_index(drop=True)
        # rebuild synthetic prices
        synth_log_prices = np.log(first_price) + sampled_returns.cumsum().values
        synth_prices = pd.DataFrame(
            np.exp(synth_log_prices), columns=tickers,
            index=pd.date_range(prices.index[0], periods=n_weeks, freq="W"),
        )
        synth_log_returns = np.log(synth_prices / synth_prices.shift(1)).dropna()

        allocator = DynamicKellyAllocator(
            lookback_weeks=lookback, risk_free_annual=risk_free_annual,
            fractional=kelly_fraction, max_weight=max_weight,
        )
        w = allocator.compute_weights(synth_log_returns).dropna()
        if len(w) < 10:
            continue
        sp = synth_prices.loc[w.index[0]:]
        kelly_pv = simulate_portfolio(sp, w, initial_capital)["portfolio_value"]
        ew_pv    = simulate_equal_weight(sp, initial_capital)["portfolio_value"]

        results.append({
            "trial":        trial,
            "kelly_final":  kelly_pv.iloc[-1],
            "kelly_cagr":   cagr(kelly_pv),
            "kelly_sharpe": sharpe_ratio(kelly_pv, risk_free_annual),
            "kelly_mdd":    max_drawdown(kelly_pv),
            "ew_final":     ew_pv.iloc[-1],
            "ew_cagr":      cagr(ew_pv),
            "ew_sharpe":    sharpe_ratio(ew_pv, risk_free_annual),
            "kelly_minus_ew": kelly_pv.iloc[-1] - ew_pv.iloc[-1],
        })

    return pd.DataFrame(results)


# ── 5. Worst rolling window ───────────────────────────────────────────────────

def rolling_window_stress(
    portfolio_values: pd.Series,
    window_weeks: int = 26,
) -> dict:
    """Find the worst N-week return episode for the portfolio."""
    rolling_ret = portfolio_values.pct_change(window_weeks)
    worst_end = rolling_ret.idxmin()
    if pd.isna(worst_end):
        return {}
    worst_start = portfolio_values.index[
        max(0, portfolio_values.index.get_loc(worst_end) - window_weeks)
    ]
    return {
        "window_weeks": window_weeks,
        "worst_start": worst_start,
        "worst_end":   worst_end,
        "worst_return": rolling_ret.min(),
        "best_return":  rolling_ret.max(),
        "median_return": rolling_ret.median(),
    }
