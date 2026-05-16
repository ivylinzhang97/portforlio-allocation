"""Performance and risk metrics for portfolio evaluation."""

import numpy as np
import pandas as pd


WEEKS_PER_YEAR = 52


def weekly_returns(portfolio_values: pd.Series) -> pd.Series:
    return portfolio_values.pct_change().dropna()


def total_return(portfolio_values: pd.Series) -> float:
    return portfolio_values.iloc[-1] / portfolio_values.iloc[0] - 1


def cagr(portfolio_values: pd.Series) -> float:
    n_weeks = len(portfolio_values) - 1
    n_years = n_weeks / WEEKS_PER_YEAR
    return (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) ** (1 / n_years) - 1


def annualised_volatility(portfolio_values: pd.Series) -> float:
    wr = weekly_returns(portfolio_values)
    return wr.std() * np.sqrt(WEEKS_PER_YEAR)


def sharpe_ratio(portfolio_values: pd.Series, risk_free_annual: float = 0.05) -> float:
    wr = weekly_returns(portfolio_values)
    rf_weekly = risk_free_annual / WEEKS_PER_YEAR
    excess = wr - rf_weekly
    if excess.std() < 1e-12:
        return np.nan
    return (excess.mean() / excess.std()) * np.sqrt(WEEKS_PER_YEAR)


def sortino_ratio(portfolio_values: pd.Series, risk_free_annual: float = 0.05) -> float:
    wr = weekly_returns(portfolio_values)
    rf_weekly = risk_free_annual / WEEKS_PER_YEAR
    excess = wr - rf_weekly
    downside = excess[excess < 0].std()
    if downside < 1e-12:
        return np.nan
    return (excess.mean() / downside) * np.sqrt(WEEKS_PER_YEAR)


def max_drawdown(portfolio_values: pd.Series) -> float:
    rolling_max = portfolio_values.cummax()
    drawdown = (portfolio_values - rolling_max) / rolling_max
    return drawdown.min()


def calmar_ratio(portfolio_values: pd.Series) -> float:
    mdd = abs(max_drawdown(portfolio_values))
    if mdd < 1e-12:
        return np.nan
    return cagr(portfolio_values) / mdd


def value_at_risk(portfolio_values: pd.Series, confidence: float = 0.95) -> float:
    """Weekly VaR at given confidence level (as a positive fraction of portfolio)."""
    wr = weekly_returns(portfolio_values)
    return -np.percentile(wr, (1 - confidence) * 100)


def summarise(
    portfolio_values: pd.Series,
    name: str = "Portfolio",
    initial_capital: float = 1_000_000.0,
    risk_free_annual: float = 0.05,
) -> dict:
    final = portfolio_values.iloc[-1]
    return {
        "Strategy": name,
        "Initial Capital": f"${initial_capital:,.0f}",
        "Final Value": f"${final:,.0f}",
        "Total Return": f"{total_return(portfolio_values):.1%}",
        "CAGR": f"{cagr(portfolio_values):.1%}",
        "Ann. Volatility": f"{annualised_volatility(portfolio_values):.1%}",
        "Sharpe Ratio": f"{sharpe_ratio(portfolio_values, risk_free_annual):.3f}",
        "Sortino Ratio": f"{sortino_ratio(portfolio_values, risk_free_annual):.3f}",
        "Max Drawdown": f"{max_drawdown(portfolio_values):.1%}",
        "Calmar Ratio": f"{calmar_ratio(portfolio_values):.3f}",
        "VaR (95%, weekly)": f"{value_at_risk(portfolio_values):.2%}",
    }
