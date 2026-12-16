import plotly.graph_objects as go


def plot_price_chart(price, ticker, fast_ma, slow_ma, trades=None):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=price.index,
            y=price["Close"],
            mode="lines",
            name="Close Price"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=price.index,
            y=price["Fast_MA"],
            mode="lines",
            name=f"{fast_ma}-Day EMA"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=price.index,
            y=price["Slow_MA"],
            mode="lines",
            name=f"{slow_ma}-Day EMA"
        )
    )

    # Trade entry and exit markers
    if trades is not None and len(trades) > 0:

        fig.add_trace(
            go.Scatter(
                x=trades["Entry Date"],
                y=trades["Entry Price"],
                mode="markers",
                name="Entry",
                marker=dict(symbol="triangle-up", size=10, color="green")
            )
        )

        fig.add_trace(
            go.Scatter(
                x=trades["Exit Date"],
                y=trades["Exit Price"],
                mode="markers",
                name="Exit",
                marker=dict(symbol="triangle-down", size=10, color="red")
            )
        )

    fig.update_layout(
        title=f"{ticker} Price with Moving Averages",
        xaxis_title="Date",
        yaxis_title="Price"
    )

    return fig


def plot_balance_chart(dates, balance_history, benchmark=None, split_date=None):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=balance_history,
            mode="lines",
            name="Strategy"
        )
    )

    if benchmark is not None:

        fig.add_trace(
            go.Scatter(
                x=benchmark.index,
                y=benchmark.values,
                mode="lines",
                name="Buy and Hold"
            )
        )

    if split_date is not None:

        fig.add_shape(
            type="line",
            x0=split_date,
            x1=split_date,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(dash="dash", color="grey")
        )

        fig.add_annotation(
            x=split_date,
            y=1,
            yref="paper",
            text="Out-of-sample →",
            showarrow=False,
            xanchor="left"
        )

    fig.update_layout(
        title="Equity (marked to market at each close)",
        xaxis_title="Date",
        yaxis_title="Balance"
    )

    return fig

def plot_spread_chart(
    spread,
    zscore,
    test_start,
    entry_z,
    exit_z,
    stop_z,
    trades=None,
    title="Spread and z-score"
):
    """Spread on top, z-score below with threshold lines. The
    formation period is shaded; trades only happen after test_start."""

    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Spread", "Rolling z-score")
    )

    fig.add_trace(
        go.Scatter(x=spread.index, y=spread.values, mode="lines", name="Spread"),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(x=zscore.index, y=zscore.values, mode="lines", name="z-score"),
        row=2,
        col=1
    )

    for level, dash in (
        (entry_z, "dash"),
        (-entry_z, "dash"),
        (exit_z, "dot"),
        (-exit_z, "dot"),
        (stop_z, "dashdot"),
        (-stop_z, "dashdot")
    ):
        fig.add_hline(
            y=level, line_dash=dash, line_color="grey", row=2, col=1
        )

    if trades is not None and len(trades) > 0:

        entry_z_values = zscore.reindex(trades["Entry Date"]).values

        exit_z_values = zscore.reindex(trades["Exit Date"]).values

        fig.add_trace(
            go.Scatter(
                x=trades["Entry Date"],
                y=entry_z_values,
                mode="markers",
                name="Entry",
                marker=dict(symbol="triangle-up", size=10, color="green")
            ),
            row=2,
            col=1
        )

        fig.add_trace(
            go.Scatter(
                x=trades["Exit Date"],
                y=exit_z_values,
                mode="markers",
                name="Exit",
                marker=dict(symbol="triangle-down", size=10, color="red")
            ),
            row=2,
            col=1
        )

    fig.add_vrect(
        x0=spread.index[0],
        x1=test_start,
        fillcolor="grey",
        opacity=0.12,
        line_width=0
    )

    fig.add_annotation(
        x=spread.index[0],
        y=1,
        xref="x",
        yref="paper",
        text="Formation",
        showarrow=False,
        xanchor="left",
        yanchor="bottom"
    )

    fig.update_layout(title=title, height=600)

    return fig
