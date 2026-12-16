import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

import streamlit as st
import pandas as pd

from functions.data import get_data, DataDownloadError
from functions.indicators import (
    calculate_moving_averages,
    calculate_atr
)
from functions.backtest import (
    run_backtest,
    equity_metrics,
    buy_and_hold_equity,
    STOP_TYPES,
    EXIT_METHODS
)
from functions.charts import (
    plot_price_chart,
    plot_balance_chart
)

from datetime import date
from dateutil.relativedelta import relativedelta


# -------------------------
# User Inputs
# -------------------------

st.title("EMA Crossover Strategy")

st.write(
    "Exponential moving average crossover with ATR "
    "stop loss and take profit."
)


st.caption(
    "Prices are split- and dividend-adjusted. Results only cover the "
    "ticker you choose, which still trades today, so they carry "
    "survivorship bias: companies that were delisted or went bankrupt "
    "are not in the data."
)


ticker = st.sidebar.text_input(
    "Ticker",
    "SPY"
).upper()


today = date.today()

one_year_ago = (
    today
    - relativedelta(years=1)
)


start_date = st.sidebar.date_input(
    "Start Date",
    value=one_year_ago
)


end_date = st.sidebar.date_input(
    "End Date",
    value=today
)


fast_ma = st.sidebar.number_input(
    "Fast MA",
    min_value=2,
    max_value=100,
    value=9
)


slow_ma = st.sidebar.number_input(
    "Slow MA",
    min_value=5,
    max_value=300,
    value=21
)


stop_type = st.sidebar.selectbox(
    "Stop Loss Type",
    STOP_TYPES
)


atr_multiplier = st.sidebar.number_input(
    "ATR Multiplier",
    min_value=0.1,
    value=1.0,
    step=0.5
)


take_profit_type = st.sidebar.selectbox(
    "Take Profit Type",
    EXIT_METHODS
)


tp_multiplier = st.sidebar.number_input(
    "Take Profit Multiplier",
    min_value=0.1,
    value=1.0,
    step=0.1
)


starting_balance = st.sidebar.number_input(
    "Starting Balance",
    value=10000
)


risk_per_trade = st.sidebar.slider(
    "Risk Per Trade",
    0.001,
    0.05,
    0.01
)


cost_bps = st.sidebar.number_input(
    "Cost Per Side (bps)",
    min_value=0.0,
    value=2.0,
    step=0.5,
    help="Commission plus slippage, in basis points of the "
         "traded value, charged on entry and on exit."
)


max_leverage = st.sidebar.number_input(
    "Max Leverage",
    min_value=0.1,
    value=1.0,
    step=0.5,
    help="Caps position value at this multiple of the balance."
)


risk_free_rate = st.sidebar.number_input(
    "Risk-Free Rate (annual %)",
    min_value=0.0,
    value=0.0,
    step=0.25,
    help="Used in the Sharpe ratio."
) / 100


out_of_sample_pct = st.sidebar.slider(
    "Out-of-Sample Period (%)",
    0,
    50,
    30,
    help="The last part of the date range is held out. Tune settings "
         "on the in-sample results only, then check them out of sample."
)


# -------------------------
# Getting Price Data
# -------------------------

# -------------------------
# Input Checks
# -------------------------

if start_date >= end_date:

    st.error("Start date must be before the end date.")

    st.stop()


if fast_ma >= slow_ma:

    st.error("Fast MA must be shorter than Slow MA.")

    st.stop()


@st.cache_data(ttl="1h", max_entries=20, show_spinner="Downloading prices...")
def load_prices(ticker, start_date, end_date):

    return get_data(ticker, start_date, end_date)


try:

    price, execution_price = load_prices(
        ticker,
        start_date,
        end_date
    )

except DataDownloadError as error:

    st.error(
        f"Couldn't download prices for {ticker}: {error}. "
        "Check your connection or try again in a minute."
    )

    st.stop()


if price is None:

    st.error(
        f"No price data for {ticker} between {start_date} and "
        f"{end_date}. Check the ticker symbol and the date range."
    )

    st.stop()


# -------------------------
# Indicators
# -------------------------

price = calculate_moving_averages(
    price,
    fast_ma,
    slow_ma
)


price = calculate_atr(
    price
)


# -------------------------
# Strategy Signal
# -------------------------

price["Signal"] = (
    (
        price["Fast_MA"]
        >
        price["Slow_MA"]
    )
    &
    (
        price["Fast_MA"].shift(1)
        <=
        price["Slow_MA"].shift(1)
    )
)


# -------------------------
# Exit Signal
# -------------------------

price["Exit_Signal"] = (
    (
        price["Fast_MA"]
        <
        price["Slow_MA"]
    )
    &
    (
        price["Fast_MA"].shift(1)
        >=
        price["Slow_MA"].shift(1)
    )
)


# -------------------------
# Price Chart
# -------------------------

# Filled in after the backtest so it can show trade markers
price_chart_slot = st.container()


# -------------------------
# Display Price Data
# -------------------------

st.subheader(
    "Price Data"
)


st.dataframe(
    price,
    width="stretch",
    height=400
)


# -------------------------
# Backtest
# -------------------------

(
    balance,
    balance_history,
    balance_dates,
    trades_list,
    max_drawdown,
    win_rate,
    average_win,
    average_loss
) = run_backtest(
    price,
    execution_price,
    starting_balance,
    risk_per_trade,
    atr_multiplier,
    tp_multiplier,
    stop_type,
    take_profit_type,
    cost_bps=cost_bps,
    max_leverage=max_leverage
)


with price_chart_slot:

    st.plotly_chart(
        plot_price_chart(
            price,
            ticker,
            fast_ma,
            slow_ma,
            trades=trades_list
        ),
        width="stretch"
    )


# -------------------------
# Results
# -------------------------

trades_count = len(
    trades_list
)


return_percentage = (
    (
        balance
        /
        starting_balance
    )
    - 1
) * 100


# -------------------------
# Display Results
# -------------------------

st.subheader(
    "Backtest Results"
)


col1, col2, col3 = st.columns(3)


col1.metric(
    "Ending Balance",
    f"${balance:,.2f}"
)


col2.metric(
    "Trades",
    trades_count
)


col3.metric(
    "Return %",
    f"{return_percentage:.2f}%"
)


col4, col5, col6, col7 = st.columns(4)


col4.metric(
    "Max Drawdown",
    f"{max_drawdown:.2f}%"
)


col5.metric(
    "Win Rate",
    f"{win_rate:.2f}%"
)


col6.metric(
    "Average Win",
    f"${average_win:,.2f}"
)


col7.metric(
    "Average Loss",
    f"-${abs(average_loss):,.2f}"
)


# -------------------------
# Risk-Adjusted Metrics and
# Out-of-Sample Split
# -------------------------

equity = pd.Series(
    balance_history,
    index=pd.DatetimeIndex(balance_dates)
)

benchmark = buy_and_hold_equity(
    price,
    starting_balance
)

split_date = None

periods = {"Full Period": equity.index}

if out_of_sample_pct > 0 and len(equity) > 10:

    split_position = int(
        len(equity) * (1 - out_of_sample_pct / 100)
    )

    split_date = equity.index[split_position]

    periods["In-Sample"] = equity.index[
        equity.index <= split_date
    ]

    periods["Out-of-Sample"] = equity.index[
        equity.index >= split_date
    ]


rows = []

for period_name, dates in periods.items():

    for label, curve in (
        ("Strategy", equity),
        ("Buy and Hold", benchmark)
    ):

        metrics = equity_metrics(
            curve.loc[dates[0]:dates[-1]],
            risk_free_rate
        )

        rows.append(
            {"Period": period_name, "Series": label, **metrics}
        )


st.subheader(
    "Risk-Adjusted Performance"
)


st.dataframe(
    pd.DataFrame(rows).style.format(
        {
            "Total Return %": "{:.2f}",
            "CAGR %": "{:.2f}",
            "Sharpe": "{:.2f}",
            "Max Drawdown %": "{:.2f}"
        },
        na_rep="n/a"
    ),
    width="stretch",
    hide_index=True
)


if trades_count < 30:

    st.warning(
        f"Only {trades_count} trades. Results this small are "
        "not statistically reliable; use a longer date range."
    )


# -------------------------
# Balance History Chart
# -------------------------

st.subheader(
    "Balance History"
)


fig2 = plot_balance_chart(
    balance_dates,
    balance_history,
    benchmark=benchmark,
    split_date=split_date
)


st.plotly_chart(
    fig2,
    width="stretch"
)