# Quant Backtester

I built this app to test trading strategies properly, after a university project left me asking how you tell a real trading signal from noise. It's written in Python with a Streamlit front end, and it pulls historical data from yfinance.

There are two strategies so far:

- **EMA Crossover**: a trend-following strategy on a single stock.
- **Pairs Trading:** a mean-reversion strategy on two cointegrated stocks, with a **Pairs Finder** to help choose the pair.

## What it does

### EMA Crossover
I enter when a fast EMA crosses a slow EMA and size each trade so I only risk a set amount at an ATR-based stop, with a cap on leverage. You can choose a static or trailing ATR stop, and exit with a fixed ATR take-profit, a trailing ATR exit or an EMA signal. Every run is compared against simply buying and holding.

### Pairs Finder
You give it a list of tickers and it tests every pair for cointegration using the Engle–Granger test. For each pair it shows the OLS hedge ratio, an ADF test on the spread and the half-life of mean reversion, sorted by p-value.

### Pairs Trading
This trades the spread $s = A - \beta B$ using a rolling z-score. I short the spread when $z > z_{\text{entry}}$, go long when $z < -z_{\text{entry}}$, and close when it reverts or hits a stop-loss.

### Results
Each backtest reports the Sharpe ratio, maximum drawdown, every trade and a balance chart.

## Keeping the backtests honest

It's easy to build a backtest that looks great but uses information you wouldn't have had at the time, so I designed around that:

- **Formation and test periods:** for pairs trading, I fit the hedge ratio and run the cointegration tests on an earlier formation period only, then trade in a separate test period with $\beta$ fixed.
- **Next-day execution:** a signal at day $t$'s close fills at day $t+1$'s open.
- **No future data in stops:** stops and position sizes use the ATR known when the signal fires.

I also include transaction costs in basis points per side, plus a borrow cost on the short leg for pairs trades.

## What I've learned

The biggest lesson so far is that exits matter as much as entries. A lot of strong entries were ruined by poor exits, so that's what I'm working on now.

## Tech stack

Python · pandas · NumPy · statsmodels · Plotly · Streamlit · yfinance

## Running it

```bash
pip install -r requirements.txt
streamlit run Home.py
```

## Project structure

```
Home.py               # Landing page
pages/
  EMA_Crossover.py    # EMA crossover backtest
  Pairs_Finder.py     # Cointegration screen
  Pairs_Trading.py    # Pairs trading backtest
functions/
  backtest.py         # Backtest engine and performance metrics
  pairs.py            # Cointegration tests and pairs backtest
  indicators.py       # EMAs and ATR
  data.py             # Data download and cleaning
  charts.py           # Plotly charts
```

*This is a personal learning project, not investment advice.*
