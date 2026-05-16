# Dynamic Kelly Portfolio Selection

Weekly rebalanced multi-asset Kelly criterion portfolio on 5 high-growth stocks with a $1,000,000 starting capital over 5 years.

## Stocks
| Ticker | Company |
|--------|---------|
| NVDA   | NVIDIA Corporation |
| AVGO   | Broadcom Inc. |
| AMD    | Advanced Micro Devices |
| TSLA   | Tesla, Inc. |
| GS     | Goldman Sachs Group |

## Strategy: Dynamic Kelly Criterion

### Theory

The **multi-asset Kelly criterion** maximises the long-run expected log-growth of wealth. For a portfolio with weight vector **w**, the Kelly objective is:

```
max  w'μ − ½ w'Σw
s.t. Σwᵢ = 1,  0 ≤ wᵢ ≤ 0.60
```

where:
- **μ** = vector of annualised expected (log) returns
- **Σ** = annualised return covariance matrix

The unconstrained closed-form solution is:

```
w* = Σ⁻¹ (μ − r·1)  [normalised to sum to 1]
```

### Dynamic (Rolling-Window) Implementation

Parameters **μ** and **Σ** are estimated on a **52-week rolling window** and updated every week:

```
At time t:
  1. Estimate μ̂ₜ, Σ̂ₜ from returns[t-52 : t]
  2. Solve constrained Kelly QP → w*ₜ
  3. Apply half-Kelly scaling: wₜ = 0.5 · w*ₜ + 0.5 · (1/n · 1)
  4. Rebalance portfolio to wₜ (10 bps round-trip cost)
```

### Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Kelly fraction | 0.50 (half-Kelly) | Reduces variance by ~50% vs full Kelly |
| Lookback window | 52 weeks | 1 year of data for stable estimates |
| Max single weight | 60% | Concentration risk cap |
| Risk-free rate | 5.0% | Approximate Fed funds rate |
| Transaction cost | 10 bps | Conservative round-trip estimate |
| Rebalance freq | Weekly | Full dynamic — tracks regime changes |

### Why Half-Kelly?

Full Kelly maximises long-run growth rate but produces extreme drawdowns in practice due to estimation error. Half-Kelly gives ~75% of the growth rate with ~50% of the variance — a much better risk-adjusted outcome when μ and Σ are uncertain.

## Benchmarks

1. **Equal Weight** — 20% each, rebalanced weekly
2. **Buy & Hold** — 20% each, no rebalancing

## Project Structure

```
portfolio-selection/
├── main.py              ← entry point: run the full simulation
├── requirements.txt
├── src/
│   ├── data_loader.py   ← yfinance download & caching
│   ├── kelly.py         ← DynamicKellyAllocator + solvers
│   ├── simulation.py    ← weekly portfolio simulation engine
│   ├── metrics.py       ← CAGR, Sharpe, Sortino, MDD, VaR …
│   └── visualise.py     ← all matplotlib/seaborn plots
├── data/                ← cached price data (auto-created)
└── plots/               ← output charts (auto-created)
    ├── 1_portfolio_growth.png
    ├── 2_drawdown.png
    ├── 3_kelly_weights.png
    ├── 4_weight_lines.png
    ├── 5_rolling_sharpe.png
    ├── 6_correlation_heatmap.png
    └── 7_return_distribution.png
```

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

Results are printed to stdout; plots saved to `./plots/`.

## Output Metrics

- **Total Return** — cumulative P&L over 5 years
- **CAGR** — compound annual growth rate
- **Sharpe Ratio** — excess return per unit of total risk
- **Sortino Ratio** — excess return per unit of downside risk
- **Max Drawdown** — worst peak-to-trough decline
- **Calmar Ratio** — CAGR / |Max Drawdown|
- **VaR (95%, weekly)** — weekly 95th-percentile loss
