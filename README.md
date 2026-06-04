# MACD-V Breadth Indicator - Streamlit App

A market breadth dashboard implementing the MACD-V (Volatility Normalized Momentum) indicator across S&P 500 constituents.

## Paper Reference

Implementation based on: [MACD-V: Volatility Normalised Momentum (SSRN 4099617)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4099617)

## Features

- **6-Panel Interactive Dashboard**:
  1. S&P 500 with Trend EMAs (20/50/100/200) and Regime Background Bands
  2. MACD-V Bull% vs Bear%
  3. Bull/Bear Ratio (Log Scale)
  4. Momentum Strength Distribution (Stacked Area)
  5. Net Momentum Indicator
  6. Histogram Breadth (OB/OS %)

- **Configurable Parameters**:
  - Data period (1Y/2Y/3Y/4Y/5Y/10Y)
  - MACD-V windows (EMA Short/Long, Signal, ATR)
  - Momentum thresholds (Extreme, Strong, Histogram OB/OS)
  - Trend EMAs (20/50/100/200)

## Formulas (Per Paper)

- `MACD-V = [(EMA(12) - EMA(26)) / ATR(26)] x 100` using Welles Wilder ATR smoothing
- `Signal = EMA(9) of MACD-V`
- `MACD-VH (Histogram) = MACD-V - Signal`

## Momentum Buckets

- Extreme OB/OS: > +150 / < -150
- Strong momentum: +50..+150 / -50..-150
- Weak/neutral: -50..+50
- Histogram Stretched: > +40 (OB) / < -40 (OS)


## Data Sources

- **S&P 500 Constituents**: current S&P 500 constituent list
- **Market Data**: yfinance (Yahoo Finance) as the primary daily OHLC source
- **Fallback OHLC**: Stooq is used only for residual ticker-level daily OHLC failures

## Notes

- Data download may take 1-2 minutes due to fetching ~500 tickers
- Results are cached for 1 hour to improve performance
- ATR is calculated using Welles Wilder’s smoothing method. This is equivalent to an exponential smoothing update with alpha = 1 / period. This differs from the standard EMA convention, where alpha = 2 / (period + 1).
- Breadth denominators are date-specific: current S&P 500 constituents with valid MACD-V signals on that date
