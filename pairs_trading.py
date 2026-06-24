"""
Pairs trading / statistical arbitrage engine: three connected modules
covering the full workflow from identifying cointegrated pairs through
generating spread mean-reversion signals to backtesting the resulting
strategy.

Module 1 -- Cointegration testing (Engle-Granger):
  Two price series are cointegrated if a linear combination of them is
  stationary, even though each series individually is not. For a pairs
  trade this means the spread between them has a tendency to mean-revert,
  which is the statistical foundation the strategy depends on. The test
  here uses the Engle-Granger two-step procedure: regress one series on
  the other, then test the residuals for stationarity using the
  Augmented Dickey-Fuller test.

Module 2 -- Spread construction and signal generation:
  Given a cointegrated pair, the spread is constructed as the residual
  from the cointegrating regression (price_A - beta * price_B). Entry
  signals fire when the spread moves more than a threshold number of
  rolling standard deviations from its rolling mean; exit signals fire
  when it reverts back toward zero. The threshold and lookback window
  are parameters worth tuning rather than defaults to leave untouched.

Module 3 -- Backtest:
  A simple long/short backtest: long the spread (long A, short B) when
  it's sufficiently negative, short the spread (short A, long B) when
  it's sufficiently positive. Position sizing is fixed for clarity
  rather than volatility-scaled, since the goal here is to demonstrate
  the strategy mechanics, not production-ready execution. Returns,
  drawdowns, trade count, and win rate are all reported.

Designed to run on real price data fetched via yfinance. Pairs:
  SPY / IVV  (two S&P 500 ETFs, nearly identical, tight spread)
  GLD / SLV  (gold / silver, cointegrated but noisier)

The two pairs are deliberately different: SPY/IVV is the textbook
cointegrated pair where the strategy almost always works; GLD/SLV is
more realistic, with a messier spread and more false signals. Running
both side by side is more honest than showing only the clean case.
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, coint


def fetch_pair(ticker_a: str, ticker_b: str,
               start: str = "2018-01-01", end: str = "2024-12-31") -> pd.DataFrame:
    """Download adjusted close prices for both tickers."""
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("pip install yfinance")

    frames = {}
    for ticker in [ticker_a, ticker_b]:
        data = yf.download(ticker, start=start, end=end,
                           auto_adjust=True, progress=False)
        if isinstance(data.columns, pd.MultiIndex):
            frames[ticker] = data[("Close", ticker)]
        else:
            frames[ticker] = data["Close"]

    df = pd.concat(frames, axis=1)
    df.columns = [ticker_a, ticker_b]
    return df.sort_index().dropna()


# ---------------------------------------------------------------------------
# MODULE 1: COINTEGRATION TESTING
# ---------------------------------------------------------------------------

def test_cointegration(price_a: pd.Series, price_b: pd.Series) -> dict:
    """Engle-Granger two-step cointegration test.

    Step 1: regress log(price_a) on log(price_b) to find the
    cointegrating vector (the hedge ratio).
    Step 2: test the residuals of that regression for stationarity
    using the Augmented Dickey-Fuller test. If the residuals are
    stationary, the pair is cointegrated.

    Also runs the Johansen-style coint() test from statsmodels as a
    second opinion, since the Engle-Granger test has low power in
    small samples.
    """
    log_a = np.log(price_a)
    log_b = np.log(price_b)

    # OLS regression to find hedge ratio
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_b, log_a)
    residuals = log_a - (slope * log_b + intercept)

    # ADF test on residuals
    adf_result = adfuller(residuals, maxlag=1, autolag=None)
    adf_stat = adf_result[0]
    adf_pvalue = adf_result[1]
    adf_critical = adf_result[4]

    # Statsmodels coint test as second opinion
    coint_stat, coint_pvalue, _ = coint(log_a, log_b)

    return {
        "hedge_ratio": slope,
        "intercept": intercept,
        "r_squared": r_value ** 2,
        "residuals": residuals,
        "adf_stat": adf_stat,
        "adf_pvalue": adf_pvalue,
        "adf_critical_1pct": adf_critical["1%"],
        "adf_critical_5pct": adf_critical["5%"],
        "cointegrated_5pct": adf_pvalue < 0.05,
        "coint_pvalue": coint_pvalue,
    }


# ---------------------------------------------------------------------------
# MODULE 2: SPREAD CONSTRUCTION AND SIGNAL GENERATION
# ---------------------------------------------------------------------------

def build_spread(price_a: pd.Series, price_b: pd.Series,
                 hedge_ratio: float, intercept: float) -> pd.Series:
    """The spread: log(price_a) - hedge_ratio * log(price_b) - intercept.
    This is the cointegrating residual from the first step, which should
    be stationary if the pair is cointegrated."""
    return np.log(price_a) - hedge_ratio * np.log(price_b) - intercept


def generate_signals(spread: pd.Series, window: int = 60,
                      entry_z: float = 2.0, exit_z: float = 0.5) -> pd.DataFrame:
    """Rolling z-score signals: enter when spread is more than entry_z
    standard deviations from its rolling mean, exit when it reverts
    within exit_z standard deviations of the mean.

    Returns a DataFrame with the spread, z-score, and position:
      +1 = long spread (long A, short B)
      -1 = short spread (short A, long B)
       0 = flat
    """
    roll_mean = spread.rolling(window).mean()
    roll_std = spread.rolling(window).std()
    zscore = (spread - roll_mean) / roll_std

    position = pd.Series(0.0, index=spread.index)
    current_pos = 0

    for i in range(len(zscore)):
        z = zscore.iloc[i]
        if np.isnan(z):
            continue
        if current_pos == 0:
            if z < -entry_z:
                current_pos = 1    # spread too low: long spread
            elif z > entry_z:
                current_pos = -1   # spread too high: short spread
        elif current_pos == 1:
            if z > -exit_z:
                current_pos = 0    # mean-reverted: exit
        elif current_pos == -1:
            if z < exit_z:
                current_pos = 0    # mean-reverted: exit
        position.iloc[i] = current_pos

    return pd.DataFrame({
        "spread": spread,
        "zscore": zscore,
        "roll_mean": roll_mean,
        "roll_std": roll_std,
        "position": position,
    })


# ---------------------------------------------------------------------------
# MODULE 3: BACKTEST
# ---------------------------------------------------------------------------

def backtest(price_a: pd.Series, price_b: pd.Series,
             signals: pd.DataFrame, hedge_ratio: float) -> dict:
    """Simple long/short backtest on the spread.

    Daily P&L: position[t-1] * (spread_return[t])
    where spread_return = return_a - hedge_ratio * return_b.

    Position sizing is fixed (1 unit of spread) for clarity.
    """
    return_a = np.log(price_a / price_a.shift(1))
    return_b = np.log(price_b / price_b.shift(1))
    spread_return = return_a - hedge_ratio * return_b

    # P&L is yesterday's position times today's spread return
    pnl = signals["position"].shift(1) * spread_return
    pnl = pnl.dropna()

    cum_pnl = pnl.cumsum()
    drawdown = cum_pnl - cum_pnl.cummax()

    # Trade counting: a trade starts when position changes from 0
    trades = signals["position"].diff().fillna(0) != 0
    n_trades = int((trades & (signals["position"] != 0)).sum())

    # Win rate: fraction of trades where position was eventually profitable
    trade_pnl = []
    in_trade = False
    trade_start_pnl = 0.0
    for i in range(len(pnl)):
        pos = signals["position"].iloc[i]
        if not in_trade and pos != 0:
            in_trade = True
            trade_start_pnl = float(cum_pnl.iloc[i])
        elif in_trade and pos == 0:
            in_trade = False
            trade_pnl.append(float(cum_pnl.iloc[i]) - trade_start_pnl)

    win_rate = sum(1 for p in trade_pnl if p > 0) / len(trade_pnl) if trade_pnl else 0.0

    return {
        "pnl": pnl,
        "cum_pnl": cum_pnl,
        "drawdown": drawdown,
        "total_return": float(cum_pnl.iloc[-1]),
        "annualized_return": float(cum_pnl.iloc[-1] / len(pnl) * 252),
        "sharpe": float(pnl.mean() / pnl.std() * np.sqrt(252)) if pnl.std() > 0 else 0.0,
        "max_drawdown": float(drawdown.min()),
        "n_trades": n_trades,
        "win_rate": win_rate,
        "pct_time_in_market": float((signals["position"] != 0).mean()),
    }


def run_pair(ticker_a: str, ticker_b: str,
             start: str = "2018-01-01", end: str = "2024-12-31",
             window: int = 60, entry_z: float = 2.0, exit_z: float = 0.5) -> dict:
    """End-to-end run for one pair: fetch, test, signal, backtest."""
    prices = fetch_pair(ticker_a, ticker_b, start, end)
    coint_result = test_cointegration(prices[ticker_a], prices[ticker_b])

    signals = generate_signals(
        build_spread(prices[ticker_a], prices[ticker_b],
                     coint_result["hedge_ratio"], coint_result["intercept"]),
        window=window, entry_z=entry_z, exit_z=exit_z,
    )

    bt = backtest(prices[ticker_a], prices[ticker_b], signals, coint_result["hedge_ratio"])

    return {
        "ticker_a": ticker_a,
        "ticker_b": ticker_b,
        "prices": prices,
        "coint": coint_result,
        "signals": signals,
        "backtest": bt,
        "window": window,
        "entry_z": entry_z,
    }


PAIRS = [
    ("SPY", "IVV"),   # two S&P 500 ETFs: textbook cointegrated
    ("GLD", "SLV"),   # gold / silver: cointegrated but noisier
]
