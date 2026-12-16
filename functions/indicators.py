import pandas as pd


def calculate_moving_averages(price, fast_ma, slow_ma):
    """Adds Fast_MA and Slow_MA exponential moving averages to a copy
    of price. Warm-up rows stay NaN, so no signal fires before each
    EMA has enough data."""

    price = price.copy()

    price["Fast_MA"] = price["Close"].ewm(
        span=fast_ma, adjust=False, min_periods=fast_ma
    ).mean()
    price["Slow_MA"] = price["Close"].ewm(
        span=slow_ma, adjust=False, min_periods=slow_ma
    ).mean()

    return price


def calculate_atr(price, atr_period=14):
    """Adds TR (true range) and ATR to a copy of price.

    ATR here is a simple rolling mean of the true range over
    atr_period bars, not Wilder's smoothing. Wilder's ATR reacts more
    slowly; values differ slightly but the use (stop distance) is the
    same. Each value uses only bars up to and including that row.
    """

    price = price.copy()

    high_low = price["High"] - price["Low"]
    high_prev_close = abs(price["High"] - price["Close"].shift(1))
    low_prev_close = abs(price["Low"] - price["Close"].shift(1))

    price["TR"] = pd.concat(
        [high_low, high_prev_close, low_prev_close],
        axis=1
    ).max(axis=1)

    price["ATR"] = price["TR"].rolling(window=atr_period).mean()

    return price
