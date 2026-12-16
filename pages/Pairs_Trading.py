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

from datetime import date
from dateutil.relativedelta import relativedelta

from functions.data import get_prices, DataDownloadError
from functions.pairs import run_pairs_backtest, trade_summary
from functions.backtest import equity_metrics
from functions.charts import plot_spread_chart, plot_balance_chart


# -------------------------
# User Inputs
# -------------------------

st.title("Pairs Trading Strategy")

st.write(
    "Trades the spread A - beta x B on its rolling z-score. Beta and "
    "the cointegration test use the formation period only; trades "
    "happen only in the later test period."
)

st.caption(
    "Prices are split- and dividend-adjusted. Results only cover "
    "tickers that still trade today, so they carry survivorship bias."
)


# Defaults come from the Pairs Finder if a pair was sent from there
selection = st.session_state.get("pairs_selection", {})

today = date.today()


ticker_a = st.sidebar.text_input(
    "Ticker A",
    selection.get("a", "KO")
).strip().upper()


ticker_b = st.sidebar.text_input(
    "Ticker B",
    selection.get("b", "PEP")
).strip().upper()


start_date = st.sidebar.date_input(
    "Start Date",
    value=selection.get("start_date", today - relativedelta(years=4))
)


end_date = st.sidebar.date_input(
    "End Date",
    value=selection.get("end_date", today)
)


formation_pct = st.sidebar.slider(
    "Formation Period (%)",
    20,
    80,
    selection.get("formation_pct", 50),
    help="Beta is estimated on this first part of the date range. "
         "Trading happens only on the rest."
)


window = st.sidebar.number_input(
    "z-score Window (days)",
    min_value=5,
    max_value=250,
    value=20
)


entry_z = st.sidebar.number_input(
    "Entry z",
    min_value=0.1,
    value=2.0,
    step=0.1,
    help="Short the spread when z is above this; long when below minus this."
)


exit_z = st.sidebar.number_input(
    "Exit z",
    min_value=0.0,
    value=0.5,
    step=0.1,
    help="Exit once z is back inside this band around 0."
)


stop_z = st.sidebar.number_input(
    "Stop-Loss z",
    min_value=0.2,
    value=4.0,
    step=0.5,
    help="Exit if the spread keeps diverging past this z."
)


starting_balance = st.sidebar.number_input(
    "Starting Balance",
    value=10000
)


leverage = st.sidebar.number_input(
    "Gross Leverage",
    min_value=0.1,
    value=1.0,
    step=0.5,
    help="Combined value of both legs as a multiple of the balance."
)


cost_bps = st.sidebar.number_input(
    "Cost Per Side (bps)",
    min_value=0.0,
    value=2.0,
    step=0.5,
    help="Commission plus slippage on each leg, charged on entry and exit."
)


borrow_rate = st.sidebar.number_input(
    "Short Borrow Cost (annual %)",
    min_value=0.0,
    value=0.0,
    step=0.25
) / 100


risk_free_rate = st.sidebar.number_input(
    "Risk-Free Rate (annual %)",
    min_value=0.0,
    value=0.0,
    step=0.25,
    help="Used in the Sharpe ratio."
) / 100


# -------------------------
# Input Checks
# -------------------------

if not ticker_a or not ticker_b or ticker_a == ticker_b:

    st.error("Choose two different tickers.")

    st.stop()


if start_date >= end_date:

    st.error("Start date must be before the end date.")

    st.stop()


if not exit_z < entry_z < stop_z:

    st.error("Need Exit z < Entry z < Stop-Loss z.")

    st.stop()


# -------------------------
# Data and Backtest
# -------------------------

@st.cache_data(ttl="1h", max_entries=20, show_spinner="Downloading prices...")
def load_prices(tickers, start_date, end_date):

    return get_prices(list(tickers), start_date, end_date)


try:

    opens, closes = load_prices(
        (ticker_a, ticker_b), start_date, end_date
    )

except DataDownloadError as error:

    st.error(
        f"Couldn't download prices: {error}. "
        "Check your connection or try again in a minute."
    )

    st.stop()


missing = [t for t in (ticker_a, ticker_b) if t not in closes.columns]

if missing:

    st.error(
        f"No price data for {', '.join(missing)} between {start_date} "
        f"and {end_date}. Check the ticker symbol and the date range."
    )

    st.stop()


try:

    result = run_pairs_backtest(
        opens,
        closes,
        ticker_a,
        ticker_b,
        formation_pct,
        window,
        entry_z,
        exit_z,
        stop_z,
        starting_balance,
        leverage=leverage,
        cost_bps=cost_bps,
        borrow_rate=borrow_rate
    )

except ValueError as error:

    st.error(str(error))

    st.stop()


stats = result["formation_stats"]

trades = result["trades"]


# -------------------------
# Formation Period
# -------------------------

st.subheader("Formation Period")

st.caption(
    f"{result['formation_start']:%Y-%m-%d} to "
    f"{result['formation_end']:%Y-%m-%d}. Trading runs from "
    f"{result['test_start']:%Y-%m-%d} to {result['test_end']:%Y-%m-%d}."
)

f1, f2, f3, f4 = st.columns(4)

f1.metric("Beta", f"{result['beta']:.3f}")

f2.metric("EG p-value", f"{stats['coint_p']:.4f}")

f3.metric("ADF p-value", f"{stats['adf_p']:.4f}")

f4.metric("Half-life", f"{stats['half_life']:.1f} days")


if stats["coint_p"] >= 0.05:

    st.warning(
        f"{ticker_a} and {ticker_b} are not cointegrated at the 5% level "
        f"in the formation period (p = {stats['coint_p']:.3f}). The spread "
        "may not mean-revert, so this backtest is unlikely to be meaningful."
    )


# -------------------------
# Spread Chart
# -------------------------

st.plotly_chart(
    plot_spread_chart(
        result["spread"],
        result["zscore"],
        result["test_start"],
        entry_z,
        exit_z,
        stop_z,
        trades=trades,
        title=f"{ticker_a} - {result['beta']:.3f} x {ticker_b}"
    ),
    width="stretch"
)


# -------------------------
# Results (test period only)
# -------------------------

balance = result["balance"]

win_rate, average_win, average_loss = trade_summary(trades)

equity = result["equity"]

metrics = equity_metrics(equity, risk_free_rate)


st.subheader("Backtest Results (test period)")


col1, col2, col3 = st.columns(3)

col1.metric("Ending Balance", f"${balance:,.2f}")

col2.metric("Trades", len(trades))

col3.metric("Return %", f"{(balance / starting_balance - 1) * 100:.2f}%")


col4, col5, col6, col7 = st.columns(4)

col4.metric("Max Drawdown", f"{metrics['Max Drawdown %']:.2f}%")

col5.metric("Win Rate", f"{win_rate:.2f}%")

col6.metric("Average Win", f"${average_win:,.2f}")

col7.metric("Average Loss", f"-${abs(average_loss):,.2f}")


# -------------------------
# Risk-Adjusted Metrics
# -------------------------

rows = [
    {"Series": "Pairs Strategy", **metrics},
    {
        "Series": f"Buy and Hold {ticker_a} + {ticker_b} (50/50)",
        **equity_metrics(result["benchmark"], risk_free_rate)
    }
]


st.subheader("Risk-Adjusted Performance (test period)")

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

st.caption(
    "Only the test period is reported. Formation-period results would "
    "be in-sample, because beta was fitted on that data."
)


if len(trades) < 30:

    st.warning(
        f"Only {len(trades)} trades. Results this small are not "
        "statistically reliable; use a longer date range."
    )


# -------------------------
# Equity Chart
# -------------------------

st.subheader("Balance History")

st.plotly_chart(
    plot_balance_chart(
        equity.index,
        equity.values,
        benchmark=result["benchmark"]
    ),
    width="stretch"
)


# -------------------------
# Trades
# -------------------------

st.subheader("Trades")

if trades.empty:

    st.info("No trades in the test period.")

else:

    st.dataframe(trades, hide_index=True, width="stretch")
