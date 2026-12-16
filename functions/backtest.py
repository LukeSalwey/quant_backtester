import pandas as pd


# --------------------------------
# Option names shared with the UI
# --------------------------------

STOP_STATIC = "Static ATR Stop"
STOP_TRAILING = "Trailing ATR Stop"

STOP_TYPES = [STOP_STATIC, STOP_TRAILING]

EXIT_FIXED_TP = "Fixed ATR TP"
EXIT_TRAILING = "Trailing ATR Exit"
EXIT_EMA = "EMA Exit"

EXIT_METHODS = [EXIT_FIXED_TP, EXIT_TRAILING, EXIT_EMA]


def _bars_by_date(execution_price):

    # --------------------------------
    # Group 15-minute bars by calendar
    # date, so a day only uses 15m bars
    # if they exist for that exact day
    # --------------------------------

    if execution_price is None or execution_price.empty:
        return {}

    execution_price = execution_price.sort_index()

    dates = execution_price.index.normalize()

    return {
        day: bars
        for day, bars in execution_price.groupby(dates)
    }


def run_backtest(
    price,
    execution_price,
    starting_balance,
    risk_per_trade,
    atr_multiplier,
    tp_multiplier,
    stop_type,
    exit_method,
    cost_bps=0.0,
    max_leverage=1.0
):
    """
    Bar-by-bar, single-position backtest.

    Timing rules (no look-ahead):
    - A crossover Signal on day t's close enters at day t+1's open.
    - The stop, take profit and size use the ATR known at day t's close.
    - An Exit_Signal on day t's close exits at day t+1's open.
    - Only one position is open at a time; new signals are ignored
      while in a trade.
    - P&L is booked on the exit date. The equity curve is marked to
      market at each day's close.
    - A day uses its 15-minute bars if they exist for that date,
      otherwise the daily bar.

    Costs and sizing:
    - cost_bps is charged on each side (entry and exit) as basis points
      of traded notional, covering commission and slippage.
    - Position size risks risk_per_trade of the balance at the stop,
      capped so notional never exceeds max_leverage x balance.
    """

    if stop_type not in STOP_TYPES:
        raise ValueError(f"Unknown stop type: {stop_type}")

    if exit_method not in EXIT_METHODS:
        raise ValueError(f"Unknown exit method: {exit_method}")

    price = price.sort_index()

    intraday = _bars_by_date(execution_price)

    balance = starting_balance

    balance_history = []

    balance_dates = []

    trades_list = []

    position = None

    # --------------------------------
    # Day 0 cannot trade: record the
    # starting balance as the first point
    # --------------------------------

    if price.empty:
        return _results(
            balance, balance_history, balance_dates, trades_list
        )

    balance_dates.append(price.index[0])

    balance_history.append(balance)

    # --------------------------------
    # Loop through daily bars
    # --------------------------------

    for k in range(1, len(price)):

        day = price.index[k]

        today = price.iloc[k]

        prev = price.iloc[k - 1]

        day_key = pd.Timestamp(day).normalize()

        if day_key in intraday:

            bars = intraday[day_key]

        else:

            bars = price.iloc[[k]]

        # --------------------------------
        # EMA exit: yesterday's close
        # crossover -> exit at today's open
        # --------------------------------

        if (
            position is not None
            and exit_method == EXIT_EMA
            and prev.get("Exit_Signal") == True
        ):

            balance = _close_position(
                position,
                bars["Open"].iloc[0],
                bars.index[0],
                balance,
                trades_list,
                cost_bps
            )

            position = None

        # --------------------------------
        # Entry: yesterday's close
        # crossover -> buy at today's open
        # --------------------------------

        if position is None and prev.get("Signal") == True:

            position = _open_position(
                entry_price=bars["Open"].iloc[0],
                entry_date=bars.index[0],
                atr_value=prev["ATR"],
                balance=balance,
                risk_per_trade=risk_per_trade,
                atr_multiplier=atr_multiplier,
                tp_multiplier=tp_multiplier,
                exit_method=exit_method,
                cost_bps=cost_bps,
                max_leverage=max_leverage
            )

        # --------------------------------
        # Walk today's bars for stops and
        # take profit
        # --------------------------------

        if position is not None:

            for bar_time, bar in bars.iterrows():

                exit_price = _check_exits(
                    position,
                    bar,
                    stop_type,
                    exit_method,
                    atr_multiplier
                )

                if exit_price is not None:

                    balance = _close_position(
                        position,
                        exit_price,
                        bar_time,
                        balance,
                        trades_list,
                        cost_bps
                    )

                    position = None

                    break

        # --------------------------------
        # Mark-to-market equity at close
        # --------------------------------

        equity = balance

        if position is not None:

            equity += (
                (today["Close"] - position["entry_price"])
                * position["size"]
                - position["entry_cost"]
            )

        balance_dates.append(day)

        balance_history.append(equity)

    # --------------------------------
    # Close any open trade at the last
    # daily close
    # --------------------------------

    if position is not None:

        balance = _close_position(
            position,
            price["Close"].iloc[-1],
            price.index[-1],
            balance,
            trades_list,
            cost_bps
        )

        balance_history[-1] = balance

    return _results(
        balance, balance_history, balance_dates, trades_list
    )


def _open_position(
    entry_price,
    entry_date,
    atr_value,
    balance,
    risk_per_trade,
    atr_multiplier,
    tp_multiplier,
    exit_method,
    cost_bps=0.0,
    max_leverage=1.0
):

    if pd.isna(atr_value) or pd.isna(entry_price):
        return None

    stop_distance = atr_multiplier * atr_value

    if stop_distance <= 0:
        return None

    size = (balance * risk_per_trade) / stop_distance

    # Cap notional at max_leverage x balance
    size = min(size, max_leverage * balance / entry_price)

    if size <= 0:
        return None

    if exit_method == EXIT_FIXED_TP:

        take_profit = entry_price + tp_multiplier * stop_distance

    else:

        take_profit = None

    return {
        "entry_date": entry_date,
        "entry_price": entry_price,
        "size": size,
        "entry_cost": size * entry_price * cost_bps / 1e4,
        "atr": atr_value,
        "stop_loss": entry_price - stop_distance,
        "take_profit": take_profit,
        "highest_price": entry_price
    }


def _check_exits(position, bar, stop_type, exit_method, atr_multiplier):

    """
    Returns an exit price if this bar exits the trade, else None.

    Stops are tested against levels set from earlier bars only. The
    highest price and trailing levels are updated after the checks,
    so a bar's high is never assumed to come before its low.
    """

    open_price = bar["Open"]

    high = bar["High"]

    low = bar["Low"]

    trail_distance = atr_multiplier * position["atr"]

    # --------------------------------
    # Stop loss (includes the trailing
    # ATR exit, which works the same way)
    # --------------------------------

    stop_level = position["stop_loss"]

    if exit_method == EXIT_TRAILING:

        stop_level = max(
            stop_level,
            position["highest_price"] - trail_distance
        )

    if low <= stop_level:

        return min(open_price, stop_level)

    # --------------------------------
    # Fixed take profit
    # --------------------------------

    take_profit = position["take_profit"]

    if take_profit is not None and high >= take_profit:

        return max(open_price, take_profit)

    # --------------------------------
    # Update trailing levels for the
    # next bar
    # --------------------------------

    if high > position["highest_price"]:

        position["highest_price"] = high

    if stop_type == STOP_TRAILING:

        position["stop_loss"] = max(
            position["stop_loss"],
            position["highest_price"] - trail_distance
        )

    return None


def _close_position(
    position, exit_price, exit_date, balance, trades_list, cost_bps=0.0
):

    exit_cost = position["size"] * exit_price * cost_bps / 1e4

    pnl = (
        (exit_price - position["entry_price"]) * position["size"]
        - position["entry_cost"]
        - exit_cost
    )

    balance += pnl

    trades_list.append(
        [
            position["entry_date"],
            position["entry_price"],
            exit_date,
            exit_price,
            position["size"],
            pnl,
            balance
        ]
    )

    return balance


def _results(balance, balance_history, balance_dates, trades_list):

    trades_list = pd.DataFrame(
        trades_list,
        columns=[
            "Entry Date",
            "Entry Price",
            "Exit Date",
            "Exit Price",
            "Position Size",
            "PnL",
            "Balance"
        ]
    )

    total_trades = len(trades_list)

    winning_trades = trades_list[trades_list["PnL"] > 0]

    losing_trades = trades_list[trades_list["PnL"] < 0]

    if total_trades > 0:

        win_rate = len(winning_trades) / total_trades * 100

    else:

        win_rate = 0

    average_win = winning_trades["PnL"].mean() if len(winning_trades) else 0

    average_loss = losing_trades["PnL"].mean() if len(losing_trades) else 0

    # --------------------------------
    # Maximum drawdown on the
    # mark-to-market equity curve
    # --------------------------------

    if balance_history:

        balance_series = pd.Series(balance_history)

        running_peak = balance_series.cummax()

        drawdown = (balance_series - running_peak) / running_peak * 100

        max_drawdown = drawdown.min()

    else:

        max_drawdown = 0

    return (
        balance,
        balance_history,
        balance_dates,
        trades_list,
        max_drawdown,
        win_rate,
        average_win,
        average_loss
    )


# --------------------------------
# Performance metrics
# --------------------------------

def _periods_per_year(index):

    """Bars per year, inferred from the data (about 252 for daily
    stocks, 365 for crypto)."""

    if len(index) < 2:
        return 252

    years = (index[-1] - index[0]).days / 365.25

    if years <= 0:
        return 252

    return (len(index) - 1) / years


def equity_metrics(equity, risk_free_rate=0.0):

    """
    Metrics for an equity curve (a pandas Series indexed by date).

    risk_free_rate is annual (e.g. 0.04 for 4%). It is converted to a
    per-period rate before being subtracted from period returns.
    Sharpe uses sample std (ddof=1) and is annualised with the
    inferred number of periods per year.
    """

    equity = equity.dropna()

    if len(equity) < 2 or equity.iloc[0] <= 0:

        return {
            "Total Return %": 0.0,
            "CAGR %": 0.0,
            "Sharpe": float("nan"),
            "Max Drawdown %": 0.0
        }

    ppy = _periods_per_year(equity.index)

    returns = equity.pct_change().dropna()

    rf_per_period = (1 + risk_free_rate) ** (1 / ppy) - 1

    excess = returns - rf_per_period

    std = excess.std(ddof=1)

    sharpe = (
        excess.mean() / std * ppy ** 0.5
        if std and std > 0
        else float("nan")
    )

    total_return = equity.iloc[-1] / equity.iloc[0] - 1

    years = (equity.index[-1] - equity.index[0]).days / 365.25

    cagr = (
        (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1
        if years > 0 and equity.iloc[-1] > 0
        else float("nan")
    )

    drawdown = equity / equity.cummax() - 1

    return {
        "Total Return %": total_return * 100,
        "CAGR %": cagr * 100,
        "Sharpe": sharpe,
        "Max Drawdown %": drawdown.min() * 100
    }


def buy_and_hold_equity(price, starting_balance):

    """Buy at the second bar's open (the first date the strategy could
    trade) and hold to the end, marked at each close. The first point
    is the starting balance on the first date, matching the strategy's
    equity curve."""

    if len(price) < 2:
        return pd.Series(dtype=float)

    entry = price["Open"].iloc[1]

    equity = starting_balance * price["Close"].iloc[1:] / entry

    start = pd.Series([starting_balance], index=[price.index[0]])

    return pd.concat([start, equity])
