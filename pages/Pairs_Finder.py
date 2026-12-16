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

from datetime import date
from dateutil.relativedelta import relativedelta

from functions.data import get_prices, DataDownloadError
from functions.pairs import find_pairs


# -------------------------
# User Inputs
# -------------------------

st.title("Pairs Finder")

st.write(
    "Tests every pair of tickers for cointegration on the formation "
    "period only. Pick a pair to backtest it on the later test period."
)


DEFAULT_TICKERS = ["KO", "PEP", "XOM", "CVX", "GLD", "GDX", "V", "MA"]


tickers = st.sidebar.multiselect(
    "Tickers",
    DEFAULT_TICKERS,
    default=DEFAULT_TICKERS,
    accept_new_options=True,
    help="Type to add any ticker."
)

tickers = [t.strip().upper() for t in tickers if t.strip()]


today = date.today()


start_date = st.sidebar.date_input(
    "Start Date",
    value=today - relativedelta(years=4)
)


end_date = st.sidebar.date_input(
    "End Date",
    value=today
)


formation_pct = st.sidebar.slider(
    "Formation Period (%)",
    20,
    80,
    50,
    help="The first part of the date range, used to estimate beta and "
         "test cointegration. The rest is the test period for trading."
)


if len(tickers) < 2:

    st.info("Choose at least two tickers.")

    st.stop()


if start_date >= end_date:

    st.error("Start date must be before the end date.")

    st.stop()


# -------------------------
# Data and Tests
# -------------------------

@st.cache_data(ttl="1h", max_entries=20, show_spinner="Downloading prices...")
def load_prices(tickers, start_date, end_date):

    return get_prices(list(tickers), start_date, end_date)


@st.cache_data(ttl="1h", max_entries=20, show_spinner="Testing pairs...")
def run_tests(tickers, start_date, end_date, formation_pct):

    _, closes = load_prices(tickers, start_date, end_date)

    return find_pairs(closes, formation_pct)


try:

    opens, closes = load_prices(tuple(tickers), start_date, end_date)

except DataDownloadError as error:

    st.error(
        f"Couldn't download prices: {error}. "
        "Check your connection or try again in a minute."
    )

    st.stop()


missing = [t for t in tickers if t not in closes.columns]

if missing:

    st.warning(f"No price data for: {', '.join(missing)}.")


if closes.shape[1] < 2:

    st.error("Need price data for at least two tickers.")

    st.stop()


results, skipped = run_tests(
    tuple(closes.columns), start_date, end_date, formation_pct
)


for message in skipped:

    st.warning(f"Skipped {message}.")


if results.empty:

    st.error("No pairs had enough shared history to test.")

    st.stop()


# -------------------------
# Results Table
# -------------------------

pair_count = len(results)

st.subheader(f"{pair_count} pairs, sorted by Engle-Granger p-value")

st.caption(
    f"Formation period: {results['Formation start'].min():%Y-%m-%d} "
    f"to {results['Formation end'].max():%Y-%m-%d}. "
    "Beta is the OLS hedge ratio of A on B; the spread is A - beta x B. "
    "Both regression orders were tested and the one with the lower "
    "Engle-Granger p-value is shown. The ADF p-value uses standard "
    "critical values, which overstate significance for a spread built "
    "from an estimated beta, so prefer the Engle-Granger p-value. "
    "\"Test EG p-value\" re-runs the test on the test period only, as a "
    "check that the relationship held; it is not used for trading."
)


expected_false = pair_count * 0.05

st.warning(
    f"With {pair_count} pairs tested, about {expected_false:.1f} would "
    "show p < 0.05 by chance alone even if none were truly "
    "cointegrated. Treat a low p-value as a reason to look closer, "
    "not as proof."
)


display = results.drop(columns=["Formation start", "Formation end"])


event = st.dataframe(
    display,
    hide_index=True,
    width="stretch",
    on_select="rerun",
    selection_mode="single-row",
    column_config={
        "Beta": st.column_config.NumberColumn(format="%.3f"),
        "EG p-value": st.column_config.NumberColumn(format="%.4f"),
        "ADF stat": st.column_config.NumberColumn(format="%.2f"),
        "ADF p-value": st.column_config.NumberColumn(format="%.4f"),
        "Half-life (days)": st.column_config.NumberColumn(format="%.1f"),
        "Correlation": st.column_config.NumberColumn(format="%.2f"),
        "Test EG p-value": st.column_config.NumberColumn(format="%.4f")
    }
)


# -------------------------
# Send a Pair to the Strategy
# -------------------------

selected_rows = event.selection.rows

if selected_rows:

    row = results.iloc[selected_rows[0]]

    st.write(
        f"Selected **{row['A']} ~ {row['B']}** "
        f"(beta {row['Beta']:.3f}, EG p-value {row['EG p-value']:.4f})."
    )

    if st.button("Backtest this pair", type="primary"):

        st.session_state["pairs_selection"] = {
            "a": row["A"],
            "b": row["B"],
            "start_date": start_date,
            "end_date": end_date,
            "formation_pct": formation_pct
        }

        st.switch_page("pages/Pairs_Trading.py")

else:

    st.caption("Select a row to backtest that pair.")
