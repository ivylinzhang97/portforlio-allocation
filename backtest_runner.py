#!/usr/bin/env python3
"""Run the full back-history retro test suite.

Tests:
  1. Sub-period (calendar-year) analysis
  2. Parameter sensitivity grid (Kelly fraction × lookback)
  3. Lookahead-bias sanity check
  4. Bootstrap robustness (200 synthetic paths)
  5. Worst rolling-window stress test
"""

import warnings
import numpy as np
import pandas as pd
from tabulate import tabulate

warnings.filterwarnings("ignore")

from src.data_loader import fetch_weekly_prices, compute_log_returns
from src.kelly import DynamicKellyAllocator
from src.simulation import simulate_portfolio, simulate_equal_weight, simulate_buy_and_hold
from src.metrics import cagr, sharpe_ratio, max_drawdown, total_return, annualised_volatility
from src.backtest import (
    subperiod_analysis,
    parameter_sensitivity,
    lookahead_bias_check,
    bootstrap_robustness,
    rolling_window_stress,
)


INITIAL_CAPITAL  = 1_000_000.0
RISK_FREE_ANNUAL = 0.05
KELLY_FRACTION   = 0.50
LOOKBACK         = 52
MAX_WEIGHT       = 0.60


def section(title: str):
    print("\n" + "=" * 76)
    print(f"  {title}")
    print("=" * 76)


def main():
    section("BACK-HISTORY RETRO TEST — Dynamic Kelly Portfolio")
    print("  Stocks    : NVDA, AVGO, AMD, TSLA, GS")
    print("  Capital   : $1,000,000")
    print(f"  Kelly f   : {KELLY_FRACTION}  |  Lookback: {LOOKBACK} wks  |  Max wt: {MAX_WEIGHT}")

    prices = fetch_weekly_prices(period_years=5)
    log_returns = compute_log_returns(prices)
    print(f"\n  Data: {len(prices)} weeks "
          f"({prices.index[0].date()} – {prices.index[-1].date()})")

    # ── Test 1: Calendar-year sub-period analysis ────────────────────────────
    section("[1/5]  Calendar-year sub-period analysis")
    sub = subperiod_analysis(
        prices, log_returns,
        initial_capital=INITIAL_CAPITAL,
        risk_free_annual=RISK_FREE_ANNUAL,
        kelly_fraction=KELLY_FRACTION,
        lookback=LOOKBACK,
        max_weight=MAX_WEIGHT,
    )
    pivot = sub.pivot_table(
        index="Year", columns="Strategy",
        values="Return", aggfunc="first",
    )[["Kelly", "EqualW", "B&H"]]
    print("\n  Annual returns by strategy:")
    print(tabulate(pivot, headers="keys", tablefmt="rounded_outline"))

    print("\n  Detailed per-year metrics:")
    print(tabulate(sub.set_index(["Year", "Strategy"]),
                   headers="keys", tablefmt="rounded_outline"))

    # Tally wins per year
    wins = {"Kelly": 0, "EqualW": 0, "B&H": 0}
    for y in sub["Year"].unique():
        yr = sub[sub["Year"] == y]
        rets = {row["Strategy"]: float(row["Return"].rstrip("%")) for _, row in yr.iterrows()}
        winner = max(rets, key=rets.get)
        wins[winner] += 1
    print(f"\n  Years-won tally: Kelly={wins['Kelly']}, EqualW={wins['EqualW']}, B&H={wins['B&H']}")

    # ── Test 2: Parameter sensitivity ────────────────────────────────────────
    section("[2/5]  Parameter sensitivity grid (Kelly fraction × lookback)")
    sens = parameter_sensitivity(
        prices, log_returns,
        initial_capital=INITIAL_CAPITAL,
        risk_free_annual=RISK_FREE_ANNUAL,
        kelly_fractions=(0.25, 0.50, 0.75, 1.00),
        lookbacks=(26, 52, 78, 104),
        max_weight=MAX_WEIGHT,
    )
    # pretty pivots
    for col, fmt in [("CAGR", "{:.1%}"), ("Sharpe", "{:.2f}"), ("MaxDD", "{:.1%}"),
                     ("Final $", "${:,.0f}")]:
        p = sens.pivot(index="Kelly Fraction", columns="Lookback (wks)", values=col)
        print(f"\n  {col} (rows=Kelly fraction, cols=lookback):")
        print(tabulate(p.applymap(fmt.format), headers="keys", tablefmt="rounded_outline"))

    # best by Sharpe & by CAGR
    best_sharpe = sens.loc[sens["Sharpe"].idxmax()]
    best_cagr   = sens.loc[sens["CAGR"].idxmax()]
    print(f"\n  Best Sharpe : f={best_sharpe['Kelly Fraction']}, "
          f"lb={int(best_sharpe['Lookback (wks)'])} → "
          f"Sharpe={best_sharpe['Sharpe']:.2f}, CAGR={best_sharpe['CAGR']:.1%}")
    print(f"  Best CAGR   : f={best_cagr['Kelly Fraction']}, "
          f"lb={int(best_cagr['Lookback (wks)'])} → "
          f"CAGR={best_cagr['CAGR']:.1%}, Sharpe={best_cagr['Sharpe']:.2f}")

    # ── Test 3: Lookahead bias check ─────────────────────────────────────────
    section("[3/5]  Lookahead-bias sanity check")
    check = lookahead_bias_check(
        prices, log_returns,
        initial_capital=INITIAL_CAPITAL,
        risk_free_annual=RISK_FREE_ANNUAL,
        kelly_fraction=KELLY_FRACTION,
        lookback=LOOKBACK,
        max_weight=MAX_WEIGHT,
    )
    print(f"\n  Causal Kelly  : final ${check['causal_final']:>12,.0f}  "
          f"| CAGR {check['causal_cagr']:.1%}  | Sharpe {check['causal_sharpe']:.2f}")
    print(f"  Leaky variant : final ${check['leaky_final']:>12,.0f}  "
          f"| CAGR {check['leaky_cagr']:.1%}  | Sharpe {check['leaky_sharpe']:.2f}")
    print(f"  Leak advantage: {check['leak_advantage_pct']:.1%}  "
          f"({'PASS' if check['passed'] else 'FAIL — possible leak in causal version'})")
    print("\n  Interpretation: the leaky variant centres its estimation window on the")
    print("  current week (uses future returns), so it MUST outperform a properly")
    print("  causal implementation.  A pass confirms no lookahead bias.")

    # ── Test 4: Bootstrap robustness ─────────────────────────────────────────
    section("[4/5]  Bootstrap robustness (200 synthetic paths)")
    print("\n  Running 200 block-bootstrap trials (this may take ~30s) …")
    boot = bootstrap_robustness(
        prices, log_returns,
        n_trials=200,
        initial_capital=INITIAL_CAPITAL,
        risk_free_annual=RISK_FREE_ANNUAL,
        kelly_fraction=KELLY_FRACTION,
        lookback=LOOKBACK,
        max_weight=MAX_WEIGHT,
        block_size=4,
    )

    pct = lambda x, q: np.percentile(x, q)
    summary = pd.DataFrame({
        "Kelly Final $":  [f"${pct(boot['kelly_final'], q):,.0f}" for q in (5, 25, 50, 75, 95)],
        "EqualW Final $": [f"${pct(boot['ew_final'],    q):,.0f}" for q in (5, 25, 50, 75, 95)],
        "Kelly CAGR":     [f"{pct(boot['kelly_cagr'],   q):.1%}"  for q in (5, 25, 50, 75, 95)],
        "Kelly Sharpe":   [f"{pct(boot['kelly_sharpe'], q):.2f}"  for q in (5, 25, 50, 75, 95)],
        "Kelly MaxDD":    [f"{pct(boot['kelly_mdd'],    q):.1%}"  for q in (5, 25, 50, 75, 95)],
    }, index=["P05", "P25", "Median", "P75", "P95"])
    print("\n  Distribution across 200 bootstrap trials:")
    print(tabulate(summary, headers="keys", tablefmt="rounded_outline"))

    win_rate = (boot["kelly_minus_ew"] > 0).mean()
    avg_edge = boot["kelly_minus_ew"].mean()
    print(f"\n  Kelly beats Equal-Weight in {win_rate:.1%} of trials")
    print(f"  Avg dollar edge: ${avg_edge:,.0f}  "
          f"(median: ${boot['kelly_minus_ew'].median():,.0f})")

    # ── Test 5: Rolling-window stress test ───────────────────────────────────
    section("[5/5]  Rolling-window stress test (worst 26-week episodes)")
    allocator = DynamicKellyAllocator(
        lookback_weeks=LOOKBACK, risk_free_annual=RISK_FREE_ANNUAL,
        fractional=KELLY_FRACTION, max_weight=MAX_WEIGHT,
    )
    weights = allocator.compute_weights(log_returns).dropna()
    sim_prices = prices.loc[weights.index[0]:]
    kelly_pv = simulate_portfolio(sim_prices, weights, INITIAL_CAPITAL)["portfolio_value"]
    ew_pv    = simulate_equal_weight(sim_prices, INITIAL_CAPITAL)["portfolio_value"]

    rows = []
    for w in (13, 26, 52):
        ks = rolling_window_stress(kelly_pv, w)
        es = rolling_window_stress(ew_pv, w)
        rows.append({
            "Window":       f"{w} wks",
            "Kelly worst":  f"{ks['worst_return']:.1%}",
            "EW worst":     f"{es['worst_return']:.1%}",
            "Kelly best":   f"{ks['best_return']:.1%}",
            "EW best":      f"{es['best_return']:.1%}",
            "Kelly worst @": str(ks["worst_end"].date()),
            "EW worst @":    str(es["worst_end"].date()),
        })
    print()
    print(tabulate(rows, headers="keys", tablefmt="rounded_outline"))

    # ── Final verdict ────────────────────────────────────────────────────────
    section("RETRO TEST VERDICT")
    passed = []
    failed = []

    if check["passed"]:
        passed.append("No lookahead bias (leaky version outperformed)")
    else:
        failed.append("Lookahead bias suspected")

    if win_rate > 0.50:
        passed.append(f"Beat Equal-Weight in {win_rate:.0%} of bootstrap trials")
    else:
        failed.append(f"Only beat Equal-Weight in {win_rate:.0%} of trials")

    if best_sharpe["Sharpe"] > 1.0:
        passed.append(f"Best Sharpe {best_sharpe['Sharpe']:.2f} > 1.0 (risk-adjusted return acceptable)")
    else:
        failed.append(f"Best Sharpe only {best_sharpe['Sharpe']:.2f}")

    kelly_wins_years = wins["Kelly"] >= max(wins["EqualW"], wins["B&H"])
    if kelly_wins_years:
        passed.append(f"Kelly won most years ({wins['Kelly']} of {sum(wins.values())})")
    else:
        failed.append("Kelly did not win the most years")

    print("\n  PASSED:")
    for p in passed:
        print(f"    [✓] {p}")
    if failed:
        print("\n  FLAGGED:")
        for f in failed:
            print(f"    [!] {f}")
    else:
        print("\n  All checks passed.")

    print("\n" + "=" * 76)
    print("  Retro test complete.")
    print("=" * 76 + "\n")


if __name__ == "__main__":
    main()
