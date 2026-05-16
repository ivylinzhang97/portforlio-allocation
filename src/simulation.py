"""Portfolio simulation engine with weekly rebalancing.

Supports:
  - Dynamic Kelly weights (rebalanced every week)
  - Equal-weight benchmark
  - Buy-and-hold benchmark
Transaction costs applied on each rebalance.
"""

import numpy as np
import pandas as pd


TRANSACTION_COST_BPS = 10   # 10 bps round-trip per rebalance


def simulate_portfolio(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    initial_capital: float = 1_000_000.0,
    transaction_cost_bps: float = TRANSACTION_COST_BPS,
    rebalance_freq: int = 1,          # rebalance every N weeks
) -> pd.DataFrame:
    """Simulate a portfolio that follows the provided weight schedule.

    Parameters
    ----------
    prices : weekly price DataFrame
    weights : DataFrame of portfolio weights (same index as prices; NaN rows are skipped)
    initial_capital : starting dollar amount
    transaction_cost_bps : round-trip transaction cost in basis points
    rebalance_freq : rebalance every this many weeks (1 = weekly)

    Returns
    -------
    DataFrame with columns: portfolio_value, cash, *tickers (shares held), turnover
    """
    tc_rate = transaction_cost_bps / 10_000.0
    tickers = prices.columns.tolist()
    n = len(tickers)

    valid_start = weights.dropna().index[0]
    prices = prices.loc[valid_start:]
    weights = weights.loc[valid_start:]

    portfolio_value = []
    turnover_series = []

    cash = 0.0
    shares = np.zeros(n)
    prev_weights = np.zeros(n)
    rebalance_counter = 0

    for t, date in enumerate(prices.index):
        price_vec = prices.loc[date].values
        w_row = weights.loc[date].values if not weights.loc[date].isna().all() else None

        # mark-to-market value
        holdings_value = (shares * price_vec).sum() + cash
        if t == 0:
            holdings_value = initial_capital

        # rebalance if we have valid weights and it's time
        if w_row is not None and (rebalance_counter % rebalance_freq == 0):
            target_value = holdings_value
            target_shares = (w_row * target_value) / price_vec

            delta_shares = np.abs(target_shares - shares)
            turnover = (delta_shares * price_vec).sum() / max(target_value, 1.0)
            cost = turnover * tc_rate * target_value

            shares = target_shares
            cash = 0.0
            holdings_value -= cost
            shares = (w_row * holdings_value) / price_vec
            prev_weights = w_row.copy()
        else:
            turnover = 0.0

        portfolio_value.append(holdings_value)
        turnover_series.append(turnover)
        rebalance_counter += 1

    result = pd.DataFrame(
        {"portfolio_value": portfolio_value, "turnover": turnover_series},
        index=prices.index,
    )
    return result


def simulate_equal_weight(
    prices: pd.DataFrame,
    initial_capital: float = 1_000_000.0,
    transaction_cost_bps: float = TRANSACTION_COST_BPS,
) -> pd.DataFrame:
    """Equal-weight benchmark, rebalanced weekly."""
    n = len(prices.columns)
    weights = pd.DataFrame(
        np.full((len(prices), n), 1.0 / n),
        index=prices.index,
        columns=prices.columns,
    )
    return simulate_portfolio(prices, weights, initial_capital, transaction_cost_bps)


def simulate_buy_and_hold(
    prices: pd.DataFrame,
    initial_capital: float = 1_000_000.0,
) -> pd.DataFrame:
    """Buy-and-hold equal-weight benchmark (invest once, never rebalance)."""
    n = len(prices.columns)
    price0 = prices.iloc[0].values
    alloc = initial_capital / n
    shares = alloc / price0

    values = (prices.values * shares).sum(axis=1)
    return pd.DataFrame({"portfolio_value": values}, index=prices.index)
