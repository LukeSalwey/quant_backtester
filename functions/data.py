from datetime import timedelta

import yfinance as yf
import pandas as pd


class DataDownloadError(Exception):
    """The download itself failed (network, rate limit, yfinance error)."""


def _clean(frame):

    # yfinance returns (Price, Ticker) MultiIndex columns for a
    # single ticker. Drop the ticker level by name so a change in
    # level order doesn't break this.
    if isinstance(frame.columns, pd.MultiIndex):

        if "Ticker" in frame.columns.names:
            frame.columns = frame.columns.droplevel("Ticker")
        else:
            frame.columns = frame.columns.droplevel(1)

    frame.index = pd.to_datetime(frame.index)

    # Remove timezone if one exists (index is already exchange-local)
    if frame.index.tz is not None:
        frame.index = frame.index.tz_localize(None)

    return frame.sort_index()


def _download(**kwargs):

    try:
        return yf.download(progress=False, **kwargs)
    except Exception as error:
        raise DataDownloadError(str(error)) from error


def get_data(ticker, start_date, end_date):
    """
    Returns (daily, fifteen_minute). Daily is None when there is no
    data for the ticker in the date range; fifteen_minute is None when
    there is no intraday data. Raises DataDownloadError if the download
    itself fails.

    Prices are split- and dividend-adjusted. end_date is inclusive.
    """

    # -------------------------
    # Daily strategy data
    # -------------------------

    # yfinance's end is exclusive, so add a day to include end_date
    price = _download(
        tickers=ticker,
        interval="1d",
        start=start_date,
        end=end_date + timedelta(days=1),
        auto_adjust=True
    )

    if price is None or price.empty:
        return None, None

    price = _clean(price)

    # -------------------------
    # 15-minute execution data
    # (yfinance only keeps ~60 days)
    # -------------------------

    try:
        execution_price = _download(
            tickers=ticker,
            interval="15m",
            period="60d",
            auto_adjust=True
        )
    except DataDownloadError:
        # Intraday data is optional; fall back to daily bars
        return price, None

    if execution_price is None or execution_price.empty:
        return price, None

    return price, _clean(execution_price)


def get_prices(tickers, start_date, end_date):
    """
    Daily adjusted prices for several tickers in one download.
    Returns (opens, closes): DataFrames with one column per ticker.
    Tickers with no data are left out; callers align pairs themselves
    with dropna. end_date is inclusive. Raises DataDownloadError if the
    download fails.
    """

    tickers = list(dict.fromkeys(tickers))

    frame = _download(
        tickers=tickers,
        interval="1d",
        start=start_date,
        end=end_date + timedelta(days=1),
        auto_adjust=True,
        group_by="column"
    )

    if frame is None or frame.empty:
        return pd.DataFrame(), pd.DataFrame()

    frame.index = pd.to_datetime(frame.index)

    if frame.index.tz is not None:
        frame.index = frame.index.tz_localize(None)

    frame = frame.sort_index()

    if isinstance(frame.columns, pd.MultiIndex):
        opens = frame["Open"]
        closes = frame["Close"]
    else:
        # Single ticker: flat columns
        opens = frame[["Open"]].set_axis(tickers, axis=1)
        closes = frame[["Close"]].set_axis(tickers, axis=1)

    opens = opens.dropna(axis=1, how="all")
    closes = closes.dropna(axis=1, how="all")

    keep = [t for t in tickers if t in closes.columns and t in opens.columns]

    return opens[keep], closes[keep]
