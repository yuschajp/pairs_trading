# Pairs Trading / Statistical Arbitrage

A statistical arbitrage engine covering the full pairs trading workflow: cointegration testing (Engle-Granger two-step procedure), spread construction and z-score signal generation, and a long/short backtest on real daily price data from 2018 to 2024.

Two pairs are analyzed deliberately chosen to tell different stories: SPY/IVV (two S&P 500 ETFs) and GLD/SLV (gold and silver). The contrast between them is the point.

## Results

| Pair    | Cointegrated? | Sharpe | Total return | Max drawdown |
|---------|---------------|--------|--------------|--------------|
| SPY/IVV | Yes (p=0.000) | 2.19   | +7.2%        | -0.15%       |
| GLD/SLV | No (p=0.236)  | -0.35  | -27.9%       | -58.4%       |

## The honest finding

SPY/IVV works exactly as expected: R² of 1.000, ADF p-value essentially zero, Sharpe of 2.19, maximum drawdown of -0.0015. The strategy is profitable here because the cointegrating relationship is structural, not statistical. Two ETFs tracking the same index cannot persistently diverge, so any spread is arbitraged away almost immediately.

GLD/SLV fails the cointegration test outright on this period (ADF p-value 0.24, coint p-value 0.44). The backtest generates -28% total return and a -58% maximum drawdown. Gold and silver are economically linked but the hedge ratio drifted enough over 2018–2024 that the spread has no stable mean to revert to. The right response to a failed cointegration test is to not trade the pair, and this backtest illustrates exactly why.

## Architecture

1. Price data fetcher: real daily adjusted close prices via Yahoo Finance — *built*
2. Cointegration tester: Engle-Granger two-step (OLS hedge ratio + ADF test on residuals), plus statsmodels coint() as a second opinion — *built*
3. Spread constructor: log(price_A) - beta * log(price_B) - intercept, the cointegrating residual — *built*
4. Signal generator: rolling z-score with configurable entry/exit thresholds and lookback window — *built*
5. Backtest: simple long/short on the spread, with cumulative P&L, Sharpe, max drawdown, trade count, and win rate — *built*
6. Dashboard: summary table, z-score charts with entry/exit bands, cumulative P&L charts — *built*

## Design decisions

The Engle-Granger procedure is used rather than Johansen's test because it's more widely understood and the interpretation is more direct: regress one series on the other, then test the residuals for stationarity. If the residuals are stationary, the pair is cointegrated. The statsmodels `coint()` function runs alongside as a second opinion, since Engle-Granger has low power in small samples.

Z-score signals use a rolling 60-day lookback rather than an expanding window. An expanding window would use all available history for the mean and standard deviation, which in the early period of a new data series gives an unreliable estimate. The 60-day rolling window is a practical choice that a live trading system would actually use.

The entry threshold of ±2.0 standard deviations and exit at ±0.5 is a starting point for comparison rather than an optimized parameter. Tuning these on the training data and evaluating on a held-out period would be the correct approach before deploying this strategy, but the current setup is designed to demonstrate the mechanics rather than maximize backtest performance.

## Getting started

Requires numpy, pandas, scipy, scikit-learn, statsmodels, and yfinance.

```bash
pip install numpy pandas scipy scikit-learn statsmodels yfinance
```

```bash
git clone <your-repo-url>
cd pairs-trading
python3 demo.py
python3 dashboard.py    # then open dashboard.html in a browser
```

## Project structure

```
pairs_trading.py    # data fetching, cointegration testing, signal generation, backtest
dashboard.py          # generates a static HTML report with z-score and P&L charts
demo.py                  # end-to-end analysis for both pairs, printed to the console
README.md
```

## Status

All five planned components are built. Natural next steps would be a rolling walk-forward cointegration test (checking whether the pair remains cointegrated over time rather than testing once on the full period), and a volatility-scaled position sizing approach (sizing the trade based on recent spread volatility rather than a fixed notional).
