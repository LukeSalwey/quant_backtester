"""
Pairs trading: pair selection tests and a spread backtest.

No look-ahead:
- The hedge ratio and all cointegration tests use the formation
  period only.
- Trades happen only in the later test period, with beta fixed.
- A z-score signal at day t's close is filled at day t+1's open.
"""

from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint


MIN_OBSERVATIONS = 60


# --------------------------------
# Formation / test split
# --------------------------------

def split_index(index, formation_pct):
    """Returns (formation_index, test_index). The first formation_pct
    percent of dates form the formation period; the rest is the test
    period. The two never overlap."""

    split = int(len(index) * formation_pct / 100)

    split = min(max(split, 1), len(index) - 1)

    return index[:split], index[split:]


# --------------------------------
# Statistics
# --------------------------------

def hedge_ratio(a, b):
    """OLS of a on b with an intercept. Returns (alpha, beta)."""

    model = sm.OLS(a.values, sm.add_constant(b.values)).fit()

    alpha, beta = model.params

    return float(alpha), float(beta)


def half_life(spread):
    """Mean-reversion half-life in bars, from
    delta_s(t) = c + lambda * s(t-1). Infinite if the spread does not
    revert (lambda >= 0)."""

    lagged = spread.shift(1).dropna()

    delta = spread.diff().dropna()

    model = sm.OLS(delta.values, sm.add_constant(lagged.values)).fit()

    lam = model.params[1]

    if lam >= 0:
        return float("inf")

    return float(-np.log(2) / lam)


def test_pair(a, b):
    """Engle-Granger and ADF tests for a regressed on b. a and b must
    be aligned, NaN-free price series (formation period only)."""

    alpha, beta = hedge_ratio(a, b)

    spread = a - beta * b

    _, coint_p, _ = coint(a.values, b.values)

    adf_stat, adf_p, *_ = adfuller(
        spread.values, autolag="AIC", result_object=False
    )

    return {
        "beta": beta,
        "alpha": alpha,
        "coint_p": float(coint_p),
        "adf_stat": float(adf_stat),
        "adf_p": float(adf_p),
        "half_life": half_life(spread),
        "correlation": float(a.corr(b)),
        "n": len(a)
    }


def find_pairs(closes, formation_pct):
    """
    Tests every pair of columns in closes (a DataFrame of daily close
    prices, one column per ticker).

    Each pair is aligned on the dates both tickers have. Tests use the
    formation period only. Engle-Granger depends on which series is the
    dependent one, so both orders are tested and the one with the lower
    p-value is kept (column "A ~ B").

    The test-period p-value re-runs the test on test data alone as a
    stability check. It is never used for trading.

    Returns (results DataFrame sorted by p-value, list of skipped pairs
    with reasons).
    """

    rows = []

    skipped = []

    for first, second in combinations(closes.columns, 2):

        pair = closes[[first, second]].dropna()

        if len(pair) < 2 * MIN_OBSERVATIONS:

            skipped.append(
                f"{first}/{second}: only {len(pair)} shared days"
            )

            continue

        formation_index, test_index = split_index(pair.index, formation_pct)

        formation = pair.loc[formation_index]

        test = pair.loc[test_index]

        if len(formation) < MIN_OBSERVATIONS:

            skipped.append(
                f"{first}/{second}: formation period too short"
            )

            continue

        best = None

        for a, b in ((first, second), (second, first)):

            result = test_pair(formation[a], formation[b])

            if best is None or result["coint_p"] < best[2]["coint_p"]:

                best = (a, b, result)

        a, b, result = best

        if len(test) >= MIN_OBSERVATIONS:

            _, test_p, _ = coint(test[a].values, test[b].values)

            test_p = float(test_p)

        else:

            test_p = float("nan")

        rows.append(
            {
                "A": a,
                "B": b,
                "Beta": result["beta"],
                "EG p-value": result["coint_p"],
                "ADF stat": result["adf_stat"],
                "ADF p-value": result["adf_p"],
                "Half-life (days)": result["half_life"],
                "Correlation": result["correlation"],
                "Formation days": result["n"],
                "Formation start": formation.index[0],
                "Formation end": formation.index[-1],
                "Test EG p-value": test_p
            }
        )

    results = pd.DataFrame(rows)

    if not results.empty:

        results = results.sort_values("EG p-value").reset_index(drop=True)

    return results, skipped


def rolling_zscore(spread, window):
    """z(t) = (s(t) - mean) / std over the last `window` bars up to and
    including t. Uses only past and current data."""

    mean = spread.rolling(window).mean()

    std = spread.rolling(window).std(ddof=1)

    return (spread - mean) / std.replace(0, np.nan)


# --------------------------------
# Backtest
# --------------------------------

def run_pairs_backtest(
    opens,
    closes,
    a,
    b,
    formation_pct,
    window,
    entry_z,
    exit_z,
    stop_z,
    starting_balance,
    leverage=1.0,
    cost_bps=0.0,
    borrow_rate=0.0
):
    """
    Backtests the spread s = A - beta * B.

    - beta is fitted on the formation period only, then held fixed.
    - z is the rolling z-score of the spread on daily closes. It may use
      formation-period closes as warm-up, since those are in the past.
    - Signals use day t-1's closing z; orders fill at day t's open.
    - Short the spread (short A, long beta*B) when z > entry_z;
      long the spread when z < -entry_z. Entries beyond stop_z are
      skipped.
    - Exit when z comes back inside exit_z (z >= -exit_z for a long,
      z <= exit_z for a short), at the stop-loss when |z| >= stop_z,
      or at the last test-period close.
    - Size: gross value of both legs = leverage x realised balance.
    - cost_bps is charged per side on each leg's traded value. Borrow
      cost accrues daily on the short leg's value at borrow_rate a year.
    - Equity is marked to market at each close. The first equity point
      is the starting balance on the last formation day.
    """

    if not 0 <= exit_z < entry_z < stop_z:
        raise ValueError("Need 0 <= exit z < entry z < stop z.")

    data = pd.DataFrame(
        {
            "open_a": opens[a],
            "open_b": opens[b],
            "close_a": closes[a],
            "close_b": closes[b]
        }
    ).dropna()

    if len(data) < 2 * MIN_OBSERVATIONS:
        raise ValueError(
            f"Only {len(data)} days with prices for both {a} and {b}."
        )

    formation_index, test_index = split_index(data.index, formation_pct)

    formation = data.loc[formation_index]

    stats = test_pair(formation["close_a"], formation["close_b"])

    beta = stats["beta"]

    spread = data["close_a"] - beta * data["close_b"]

    z = rolling_zscore(spread, window)

    test_start = data.index.get_loc(test_index[0])

    balance = starting_balance

    position = None

    trades = []

    equity_dates = [formation_index[-1]]

    equity_values = [balance]

    position_series = []

    def close_position(day, price_a, price_b, reason, z_value):

        nonlocal balance

        qty_a = position["qty_a"]

        qty_b = position["qty_b"]

        gross = (
            qty_a * (price_a - position["entry_a"])
            + qty_b * (price_b - position["entry_b"])
        )

        exit_cost = (
            (abs(qty_a) * price_a + abs(qty_b) * price_b)
            * cost_bps / 1e4
        )

        pnl = gross - position["entry_cost"] - exit_cost - position["borrow"]

        balance += pnl

        trades.append(
            {
                "Side": (
                    "Long spread" if position["side"] > 0
                    else "Short spread"
                ),
                "Entry Date": position["entry_date"],
                "Entry z": position["entry_z"],
                "Exit Date": day,
                "Exit z": z_value,
                "Exit Reason": reason,
                f"{a} Qty": qty_a,
                f"{b} Qty": qty_b,
                "Costs": position["entry_cost"] + exit_cost,
                "Borrow": position["borrow"],
                "PnL": pnl,
                "Balance": balance
            }
        )

    for k in range(test_start, len(data)):

        day = data.index[k]

        row = data.iloc[k]

        prev_z = z.iloc[k - 1]

        # --------------------------------
        # Exits at today's open, from
        # yesterday's closing z
        # --------------------------------

        if position is not None and not pd.isna(prev_z):

            side = position["side"]

            reason = None

            if side > 0 and prev_z <= -stop_z:
                reason = "Stop loss"
            elif side < 0 and prev_z >= stop_z:
                reason = "Stop loss"
            elif side > 0 and prev_z >= -exit_z:
                reason = "Mean reversion"
            elif side < 0 and prev_z <= exit_z:
                reason = "Mean reversion"

            if reason is not None:

                close_position(
                    day, row["open_a"], row["open_b"], reason, prev_z
                )

                position = None

        # --------------------------------
        # Entries at today's open
        # --------------------------------

        if position is None and not pd.isna(prev_z):

            side = 0

            if entry_z < prev_z < stop_z:
                side = -1
            elif -stop_z < prev_z < -entry_z:
                side = 1

            if side != 0:

                unit_value = row["open_a"] + abs(beta) * row["open_b"]

                units = leverage * balance / unit_value

                qty_a = side * units

                qty_b = -side * beta * units

                entry_cost = (
                    (abs(qty_a) * row["open_a"] + abs(qty_b) * row["open_b"])
                    * cost_bps / 1e4
                )

                position = {
                    "side": side,
                    "qty_a": qty_a,
                    "qty_b": qty_b,
                    "entry_a": row["open_a"],
                    "entry_b": row["open_b"],
                    "entry_date": day,
                    "entry_z": prev_z,
                    "entry_cost": entry_cost,
                    "borrow": 0.0
                }

        # --------------------------------
        # Borrow cost and mark to market
        # at today's close
        # --------------------------------

        equity = balance

        if position is not None:

            days = (day - data.index[k - 1]).days

            short_value = (
                (abs(position["qty_a"]) * row["close_a"]
                 if position["qty_a"] < 0 else 0)
                + (abs(position["qty_b"]) * row["close_b"]
                   if position["qty_b"] < 0 else 0)
            )

            position["borrow"] += short_value * borrow_rate * days / 365

            equity += (
                position["qty_a"] * (row["close_a"] - position["entry_a"])
                + position["qty_b"] * (row["close_b"] - position["entry_b"])
                - position["entry_cost"]
                - position["borrow"]
            )

        equity_dates.append(day)

        equity_values.append(equity)

        position_series.append(0 if position is None else position["side"])

    # --------------------------------
    # Close at the last test close
    # --------------------------------

    if position is not None:

        last = data.iloc[-1]

        close_position(
            data.index[-1],
            last["close_a"],
            last["close_b"],
            "End of test period",
            z.iloc[-1]
        )

        position = None

        equity_values[-1] = balance

    # --------------------------------
    # Equal-weight buy-and-hold of both
    # legs over the test period
    # --------------------------------

    first_test = data.loc[test_index[0]]

    benchmark = pd.concat(
        [
            pd.Series([starting_balance], index=[formation_index[-1]]),
            starting_balance / 2 * (
                data.loc[test_index, "close_a"] / first_test["open_a"]
                + data.loc[test_index, "close_b"] / first_test["open_b"]
            )
        ]
    )

    return {
        "beta": beta,
        "formation_stats": stats,
        "formation_start": formation_index[0],
        "formation_end": formation_index[-1],
        "test_start": test_index[0],
        "test_end": test_index[-1],
        "spread": spread,
        "zscore": z,
        "equity": pd.Series(equity_values, index=pd.DatetimeIndex(equity_dates)),
        "position": pd.Series(position_series, index=test_index),
        "trades": pd.DataFrame(trades),
        "benchmark": benchmark,
        "balance": balance
    }


def trade_summary(trades):
    """Win rate (%), average win and average loss (negative), matching
    the EMA page's metrics."""

    if trades.empty:
        return 0.0, 0.0, 0.0

    wins = trades.loc[trades["PnL"] > 0, "PnL"]

    losses = trades.loc[trades["PnL"] < 0, "PnL"]

    return (
        len(wins) / len(trades) * 100,
        wins.mean() if len(wins) else 0.0,
        losses.mean() if len(losses) else 0.0
    )
