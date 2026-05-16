#!/usr/bin/env python3
"""Dynamic Kelly Portfolio Selection — main runner.

Stocks  : NVDA, AVGO, AMD, TSLA, GS
Period  : 5 years (weekly data)
Capital : $1,000,000
Strategy: Rolling-window multi-asset Kelly criterion (half-Kelly, constrained)
"""

import sys
import warnings
import pandas as pd
from tabulate import tabulate

warnings.filterwarnings("ignore")

from src.data_loader import fetch_weekly_prices, compute_log_returns
from src.kelly import DynamicKellyAllocator
from src.simulation import simulate_portfolio, simulate_equal_weight, simulate_buy_and_hold
from src.metrics import summarise
from src.visualise import (
    plot_portfolio_growth,
    plot_drawdown,
    plot_kelly_weights,
    plot_weight_lines,
    plot_rolling_sharpe,
    plot_correlation_heatmap,
    plot_return_distribution,
)

# ── configuration ─────────────────────────────────────────────────────────────

INITIAL_CAPITAL   = 1_000_000.0
RISK_FREE_ANNUAL  = 0.05        # 5% — approximate Fed funds rate environment
KELLY_FRACTION    = 0.50        # half-Kelly (reduces variance vs full Kelly)
LOOKBACK_WEEKS    = 52          # 1-year rolling window for parameter estimation
MAX_WEIGHT        = 0.60        # no single asset can exceed 60%
PERIOD_YEARS      = 5


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  Dynamic Kelly Portfolio Selection — 5-Stock, $1M, 5-Year Simulation")
    print("=" * 70)

    # 1. Load data
    print("\n[1/5] Loading weekly price data …")
    prices = fetch_weekly_prices(period_years=PERIOD_YEARS)
    print(f"      {len(prices)} weekly observations | {prices.index[0].date()} – {prices.index[-1].date()}")
    print(f"      Stocks: {', '.join(prices.columns.tolist())}\n")

    log_returns = compute_log_returns(prices)

    # Print basic stats
    ann_ret = log_returns.mean() * 52
    ann_vol = log_returns.std() * (52 ** 0.5)
    print("  Annualised stats (full period):")
    stats_df = pd.DataFrame({"Return": ann_ret, "Volatility": ann_vol})
    print(tabulate(stats_df.applymap(lambda x: f"{x:.1%}"), headers="keys", tablefmt="rounded_outline"))

    # 2. Compute dynamic Kelly weights
    print("\n[2/5] Computing dynamic Kelly weights …")
    allocator = DynamicKellyAllocator(
        lookback_weeks=LOOKBACK_WEEKS,
        risk_free_annual=RISK_FREE_ANNUAL,
        fractional=KELLY_FRACTION,
        max_weight=MAX_WEIGHT,
        method="constrained",
    )
    weights = allocator.compute_weights(log_returns)
    valid_weights = weights.dropna()
    print(f"      Weight computation done — {len(valid_weights)} rebalance points")
    print(f"      Avg weights: { {t: f'{valid_weights[t].mean():.1%}' for t in valid_weights.columns} }")

    # 3. Simulate portfolios
    print("\n[3/5] Simulating portfolios …")
    sim_prices = prices.loc[valid_weights.index[0]:]

    kelly_result = simulate_portfolio(sim_prices, valid_weights, INITIAL_CAPITAL)
    ew_result    = simulate_equal_weight(sim_prices, INITIAL_CAPITAL)
    bh_result    = simulate_buy_and_hold(sim_prices, INITIAL_CAPITAL)

    kelly_vals = kelly_result["portfolio_value"]
    ew_vals    = ew_result["portfolio_value"]
    bh_vals    = bh_result["portfolio_value"]

    print(f"      Dynamic Kelly  final: ${kelly_vals.iloc[-1]:>12,.0f}")
    print(f"      Equal Weight   final: ${ew_vals.iloc[-1]:>12,.0f}")
    print(f"      Buy & Hold     final: ${bh_vals.iloc[-1]:>12,.0f}")

    # 4. Performance metrics
    print("\n[4/5] Computing performance metrics …")
    rows = [
        summarise(kelly_vals, "Dynamic Kelly (half-Kelly, constrained)", INITIAL_CAPITAL, RISK_FREE_ANNUAL),
        summarise(ew_vals,    "Equal Weight Benchmark",                  INITIAL_CAPITAL, RISK_FREE_ANNUAL),
        summarise(bh_vals,    "Buy & Hold Benchmark",                    INITIAL_CAPITAL, RISK_FREE_ANNUAL),
    ]
    df_metrics = pd.DataFrame(rows).set_index("Strategy")
    print()
    print(tabulate(df_metrics.T, headers="keys", tablefmt="rounded_outline"))

    # Kelly advantage summary
    kelly_final = kelly_vals.iloc[-1]
    ew_final    = ew_vals.iloc[-1]
    bh_final    = bh_vals.iloc[-1]
    print(f"\n  Kelly vs Equal Weight: +${kelly_final - ew_final:,.0f} ({(kelly_final/ew_final - 1):.1%})")
    print(f"  Kelly vs Buy & Hold  : +${kelly_final - bh_final:,.0f} ({(kelly_final/bh_final - 1):.1%})")

    # Weekly turnover
    avg_turnover = kelly_result["turnover"].mean()
    print(f"  Avg weekly turnover  : {avg_turnover:.1%}")

    # 5. Plots
    print("\n[5/5] Generating plots …")
    plot_portfolio_growth(kelly_vals, ew_vals, bh_vals)
    plot_drawdown(kelly_vals, ew_vals, bh_vals)
    plot_kelly_weights(valid_weights)
    plot_weight_lines(valid_weights)
    plot_rolling_sharpe(kelly_vals, ew_vals)
    plot_correlation_heatmap(log_returns)
    plot_return_distribution(kelly_vals, ew_vals)

    print("\n" + "=" * 70)
    print("  Done!  All plots saved to ./plots/")
    print("=" * 70)

    return {
        "kelly_values": kelly_vals,
        "ew_values": ew_vals,
        "bh_values": bh_vals,
        "weights": valid_weights,
        "metrics": df_metrics,
    }


if __name__ == "__main__":
    results = main()
