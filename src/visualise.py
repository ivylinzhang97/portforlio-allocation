"""Plotting utilities for portfolio analysis."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns


OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE = {
    "Dynamic Kelly": "#1f77b4",
    "Equal Weight": "#ff7f0e",
    "Buy & Hold": "#2ca02c",
}

TICKER_COLORS = {
    "NVDA": "#76b900",
    "AVGO": "#cc0000",
    "AMD": "#ED1C24",
    "TSLA": "#e31937",
    "GS":   "#6699cc",
}


def _save(fig, filename: str):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved → plots/{filename}")
    plt.close(fig)


def plot_portfolio_growth(
    kelly_vals: pd.Series,
    ew_vals: pd.Series,
    bh_vals: pd.Series,
):
    fig, ax = plt.subplots(figsize=(14, 6))
    for label, series, color in [
        ("Dynamic Kelly", kelly_vals, PALETTE["Dynamic Kelly"]),
        ("Equal Weight",  ew_vals,   PALETTE["Equal Weight"]),
        ("Buy & Hold",    bh_vals,   PALETTE["Buy & Hold"]),
    ]:
        ax.plot(series.index, series / 1e6, label=label, color=color, lw=2)

    ax.set_title("Portfolio Growth — $1M Initial Investment (5 Years)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Portfolio Value ($M)", fontsize=11)
    ax.set_xlabel("")
    ax.legend(fontsize=11)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    plt.xticks(rotation=30)
    ax.grid(alpha=0.3)
    _save(fig, "1_portfolio_growth.png")


def plot_drawdown(
    kelly_vals: pd.Series,
    ew_vals: pd.Series,
    bh_vals: pd.Series,
):
    def dd(s):
        return (s - s.cummax()) / s.cummax() * 100

    fig, ax = plt.subplots(figsize=(14, 5))
    for label, series, color in [
        ("Dynamic Kelly", kelly_vals, PALETTE["Dynamic Kelly"]),
        ("Equal Weight",  ew_vals,   PALETTE["Equal Weight"]),
        ("Buy & Hold",    bh_vals,   PALETTE["Buy & Hold"]),
    ]:
        ax.fill_between(series.index, dd(series), 0, alpha=0.25, color=color)
        ax.plot(series.index, dd(series), label=label, color=color, lw=1.5)

    ax.set_title("Drawdown Comparison", fontsize=14, fontweight="bold")
    ax.set_ylabel("Drawdown (%)", fontsize=11)
    ax.legend(fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    plt.xticks(rotation=30)
    ax.grid(alpha=0.3)
    _save(fig, "2_drawdown.png")


def plot_kelly_weights(weights: pd.DataFrame):
    valid = weights.dropna()
    fig, ax = plt.subplots(figsize=(14, 5))
    bottom = np.zeros(len(valid))
    for ticker in valid.columns:
        color = TICKER_COLORS.get(ticker, None)
        ax.bar(valid.index, valid[ticker], bottom=bottom, label=ticker,
               color=color, width=5, alpha=0.85)
        bottom += valid[ticker].values

    ax.set_title("Dynamic Kelly Weights Over Time", fontsize=14, fontweight="bold")
    ax.set_ylabel("Allocation Weight", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", fontsize=10, ncol=5)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    plt.xticks(rotation=30)
    ax.grid(alpha=0.2, axis="y")
    _save(fig, "3_kelly_weights.png")


def plot_weight_lines(weights: pd.DataFrame):
    valid = weights.dropna()
    fig, ax = plt.subplots(figsize=(14, 5))
    for ticker in valid.columns:
        color = TICKER_COLORS.get(ticker, None)
        ax.plot(valid.index, valid[ticker] * 100, label=ticker, color=color, lw=2)

    ax.set_title("Kelly Weight Evolution per Asset", fontsize=14, fontweight="bold")
    ax.set_ylabel("Weight (%)", fontsize=11)
    ax.legend(fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    plt.xticks(rotation=30)
    ax.grid(alpha=0.3)
    _save(fig, "4_weight_lines.png")


def plot_rolling_sharpe(kelly_vals: pd.Series, ew_vals: pd.Series, window: int = 26):
    def rolling_sharpe(s, w):
        wr = s.pct_change()
        return (wr.rolling(w).mean() / wr.rolling(w).std()) * (52 ** 0.5)

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(kelly_vals.index, rolling_sharpe(kelly_vals, window),
            label="Dynamic Kelly", color=PALETTE["Dynamic Kelly"], lw=2)
    ax.plot(ew_vals.index, rolling_sharpe(ew_vals, window),
            label="Equal Weight", color=PALETTE["Equal Weight"], lw=2)
    ax.axhline(0, color="black", lw=0.8, linestyle="--")
    ax.set_title(f"Rolling {window}-Week Sharpe Ratio", fontsize=14, fontweight="bold")
    ax.set_ylabel("Sharpe Ratio (annualised)", fontsize=11)
    ax.legend(fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    plt.xticks(rotation=30)
    ax.grid(alpha=0.3)
    _save(fig, "5_rolling_sharpe.png")


def plot_correlation_heatmap(log_returns: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 6))
    corr = log_returns.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdYlGn",
        vmin=-1, vmax=1, linewidths=0.5, ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Weekly Return Correlation (Full Period)", fontsize=13, fontweight="bold")
    _save(fig, "6_correlation_heatmap.png")


def plot_return_distribution(kelly_vals: pd.Series, ew_vals: pd.Series):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    for ax, (label, series, color) in zip(axes, [
        ("Dynamic Kelly", kelly_vals, PALETTE["Dynamic Kelly"]),
        ("Equal Weight",  ew_vals,   PALETTE["Equal Weight"]),
    ]):
        wr = series.pct_change().dropna() * 100
        ax.hist(wr, bins=60, color=color, alpha=0.75, edgecolor="white", lw=0.3)
        ax.axvline(wr.mean(), color="black", lw=1.5, linestyle="--", label=f"Mean {wr.mean():.2f}%")
        ax.set_title(f"{label} — Weekly Return Distribution", fontsize=12)
        ax.set_xlabel("Weekly Return (%)")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(alpha=0.3)
    _save(fig, "7_return_distribution.png")
