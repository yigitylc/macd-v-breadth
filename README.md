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
  - Data period (1Y/3Y/5Y/10Y/Max)
  - MACD-V windows (EMA Short/Long, Signal, ATR)
  - Momentum thresholds (Extreme, Strong, Histogram OB/OS)
  - Trend EMAs (20/50/100/200)

- **Toggle Options**:
  - Show/Hide Stage Background Bands
  - Show/Hide SPX EMAs
  - Show/Hide Annotations

## Formulas (Per Paper)

- `MACD-V = [(EMA(12) - EMA(26)) / ATR(26)] x 100` using Welles Wilder ATR smoothing
- `Signal = EMA(9) of MACD-V`
- `MACD-VH (Histogram) = MACD-V - Signal`

## Momentum Buckets

- Extreme OB/OS: > +150 / < -150
- Strong momentum: +50..+150 / -50..-150
- Weak/neutral: -50..+50
- Histogram Stretched: > +40 (OB) / < -40 (OS)

## Local Run (Windows PowerShell)

```powershell
cd streamlit_apps/macd-v-breadth

# Create virtual environment
python -m venv .venv

# Activate
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Run the app
python -m streamlit run app.py
```

The app will open at http://localhost:8501

## Streamlit Community Cloud Deployment

1. Push this folder to a GitHub repository
2. Go to https://share.streamlit.io
3. Connect your GitHub repo
4. Set the main file path to `app.py`
5. Deploy

No secrets required - the app uses public data sources (yfinance, GitHub datasets).

## Data Sources

- **S&P 500 Constituents**: GitHub datasets / Wikipedia (fallback chain)
- **Market Data**: yfinance (Yahoo Finance)

## Notes

- Data download may take 1-2 minutes due to fetching ~500 tickers
- Results are cached for 1 hour to improve performance
- Wilder smoothing is used for ATR (alpha = 1/period, not 2/(period+1))
