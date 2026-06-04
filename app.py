"""
MACD-V Breadth Indicator - Streamlit App

Implementation per: "MACD-V: Volatility Normalised Momentum" (SSRN 4099617)

Formulas:
- MACD-V = [(EMA(12) - EMA(26)) / ATR(26)] x 100 using Welles Wilder ATR smoothing
- Signal = EMA(9) of MACD-V
- MACD-VH (Histogram) = MACD-V - Signal

Momentum Buckets (Paper Framework):
- Extreme OB/OS: > +150 / < -150
- Strong momentum: +50..+150 / -50..-150
- Weak/neutral: -50..+50

Histogram Stretched Levels: > +40 (OB) / < -40 (OS)
"""

import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Tuple, List, Dict, Any
import streamlit as st

# -----------------------------------------------------------------------------
# Page Config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="MACD-V Breadth Indicator",
    layout="wide",
)

st.title("MACD-V Breadth Indicator")
st.markdown("Volatility-normalized momentum breadth analysis for S&P 500 constituents.")

# -----------------------------------------------------------------------------
# Sidebar Configuration
# -----------------------------------------------------------------------------
st.sidebar.header("Settings")

# Date range presets
period_options = {
    "1Y": "1y",
    "2Y": "2y",
    "3Y": "3y",
    "4Y": "4y",
    "5Y": "5y",
    "10Y": "10y"
}
selected_period_label = st.sidebar.selectbox(
    "Data Period",
    options=list(period_options.keys()),
    index=4,  # Default: 5Y
    help="Historical data period to fetch"
)
PERIOD = period_options[selected_period_label]

# MACD-V Parameters
st.sidebar.subheader("MACD-V Parameters")
col1, col2 = st.sidebar.columns(2)
with col1:
    EMA_SHORT = st.number_input("EMA Short", value=12, min_value=2, max_value=50)
    SIG_WIN = st.number_input("Signal EMA", value=9, min_value=2, max_value=50)
with col2:
    EMA_LONG = st.number_input("EMA Long", value=26, min_value=5, max_value=100)
    ATR_WIN = st.number_input("ATR Window", value=26, min_value=5, max_value=100)

# Threshold Parameters
st.sidebar.subheader("Momentum Thresholds")
col1, col2 = st.sidebar.columns(2)
with col1:
    EXTREME_THRESHOLD = st.number_input("Extreme", value=150.0, min_value=50.0, max_value=300.0)
    HISTOGRAM_OB_THRESHOLD = st.number_input("Hist OB", value=40.0, min_value=10.0, max_value=100.0)
with col2:
    STRONG_THRESHOLD = st.number_input("Strong", value=50.0, min_value=10.0, max_value=150.0)
    HISTOGRAM_OS_THRESHOLD = st.number_input("Hist OS", value=-40.0, min_value=-100.0, max_value=-10.0)

# Trend EMAs
st.sidebar.subheader("Trend EMAs")
col1, col2 = st.sidebar.columns(2)
with col1:
    EMA_20 = st.number_input("EMA 20", value=20, min_value=5, max_value=50)
    EMA_100 = st.number_input("EMA 100", value=100, min_value=50, max_value=200)
with col2:
    EMA_50 = st.number_input("EMA 50", value=50, min_value=20, max_value=100)
    EMA_200 = st.number_input("EMA 200", value=200, min_value=100, max_value=400)

# Toggle switches
st.sidebar.subheader("Display Options")
show_regime_bands = st.sidebar.checkbox("Show Stage Background Bands on SPX panel", value=True)
show_emas = st.sidebar.checkbox("Show SPX EMAs (20/50/100/200)", value=True)
show_annotations = st.sidebar.checkbox("Show annotations", value=True)

# Derived parameters
WARMUP_BARS = max(ATR_WIN, EMA_LONG, EMA_200) * 2
CHUNK_SIZE = 50
HISTORICAL_MEMBERSHIP_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "sp500_ticker_start_end.csv"
)
HISTORICAL_MEMBERSHIP_SOURCE = "fja05680/sp500: sp500_ticker_start_end.csv"
STOOQ_DAILY_URL = "https://stooq.com/q/d/l/"

# Regime colors
REGIME_COLORS = {
    'Stage1_Recovery': 'rgba(144, 238, 144, 0.3)',
    'Stage2_Bull': 'rgba(0, 128, 0, 0.3)',
    'Stage3_Weakness': 'rgba(255, 255, 0, 0.3)',
    'Stage4_EarlyBear': 'rgba(255, 165, 0, 0.3)',
    'Stage5_Bear': 'rgba(255, 0, 0, 0.3)',
    'Stage6_BearRally': 'rgba(255, 192, 203, 0.3)',
}

# -----------------------------------------------------------------------------
# Methodology Expander
# -----------------------------------------------------------------------------
with st.expander("Methodology (Paper Reference)"):
    st.markdown("""
**Paper:** [MACD-V: Volatility Normalised Momentum (SSRN 4099617)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4099617)

**Formulas:**
- `MACD-V = [(EMA(12) - EMA(26)) / ATR(26)] x 100` using Welles Wilder ATR smoothing
- `Signal = EMA(9) of MACD-V`
- `MACD-VH (Histogram) = MACD-V - Signal`

**Momentum Buckets:**
- Extreme OB/OS: > +150 / < -150
- Strong momentum: +50..+150 / -50..-150
- Weak/neutral: -50..+50

**Histogram Stretched Levels:** > +40 (OB) / < -40 (OS)

**Trend Regime Classification (based on SPX vs 50/200 EMAs):**
- Stage 1 (Recovery): Price > EMA200 but EMA50 < EMA200
- Stage 2 (Bull): Price > EMA50 > EMA200
- Stage 3 (Weakness): EMA50 > EMA200 but Price between them
- Stage 4 (Early Bear): EMA50 > EMA200 but Price < EMA200
- Stage 5 (Bear): Price < EMA50 < EMA200
- Stage 6 (Bear Rally): Price > EMA50 but Price < EMA200, EMA50 < EMA200

**Notes:**
- This implementation follows the paper's definitions exactly.
- ATR is calculated using Welles Wilder’s smoothing method. This is equivalent to an exponential smoothing update with alpha = 1 / period. This differs from the standard EMA convention, where alpha = 2 / (period + 1).
- Production breadth uses the current S&P 500 constituent list.
- Price data is fetched from Yahoo Finance first, with Stooq used only for residual current-constituent OHLC failures.
- The breadth denominator is dynamic by date and includes only tickers with valid MACD-V signal data.
    """)

# -----------------------------------------------------------------------------
# Data Fetching Functions
# -----------------------------------------------------------------------------
def _to_yahoo_ticker(ticker: Any) -> str:
    """Normalize S&P ticker spelling to Yahoo Finance style."""
    return str(ticker).strip().upper().replace('.', '-')


def _clean_tickers(tickers: List[str], dedupe_alphabet: bool = False) -> List[str]:
    """Clean ticker symbols for Yahoo Finance compatibility."""
    tickers = [_to_yahoo_ticker(t) for t in tickers if pd.notna(t)]
    seen = set()
    unique = []
    for t in tickers:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    tickers = unique
    if dedupe_alphabet and 'GOOG' in tickers and 'GOOGL' in tickers:
        tickers = [t for t in tickers if t != 'GOOGL']
    return tickers


def normalize_membership_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize ticker membership intervals from fja05680/sp500."""
    required = {'ticker', 'start_date', 'end_date'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Membership file missing columns: {', '.join(sorted(missing))}")

    out = df[list(required)].copy()
    out['ticker'] = out['ticker'].map(_to_yahoo_ticker)
    out['start_date'] = pd.to_datetime(out['start_date'], errors='coerce').dt.normalize()
    out['end_date'] = pd.to_datetime(out['end_date'], errors='coerce').dt.normalize()
    out = out.dropna(subset=['ticker', 'start_date'])
    out = out[(out['end_date'].isna()) | (out['end_date'] >= out['start_date'])]
    out = out.sort_values(['ticker', 'start_date', 'end_date'], na_position='last')
    return out.reset_index(drop=True)


@st.cache_data(ttl=86400, show_spinner=False)
def load_sp500_membership_intervals() -> pd.DataFrame:
    """Load experimental point-in-time S&P 500 membership intervals."""
    df = pd.read_csv(HISTORICAL_MEMBERSHIP_URL)
    intervals = normalize_membership_intervals(df)
    if intervals.empty:
        raise RuntimeError("Historical S&P 500 membership source returned no intervals")
    return intervals


def resolve_period_window(
    period: str,
    membership_start: pd.Timestamp,
    warmup_bars: int,
    today: pd.Timestamp = None
) -> Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Return chart start, download start, and exclusive download end."""
    as_of = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today).normalize()
    if period == "max":
        chart_start = pd.Timestamp(membership_start).normalize()
    elif period.endswith("y") and period[:-1].isdigit():
        chart_start = as_of - pd.DateOffset(years=int(period[:-1]))
    else:
        raise ValueError(f"Unsupported period: {period}")

    warmup_days = max(int(warmup_bars * 2), 365)
    download_start = (chart_start - pd.Timedelta(days=warmup_days)).normalize()
    download_end = (as_of + pd.Timedelta(days=1)).normalize()
    return chart_start.normalize(), download_start, download_end


def resolve_current_period_window(
    period: str,
    warmup_bars: int,
    today: pd.Timestamp = None
) -> Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Return chart start, warmup-adjusted download start, and exclusive end."""
    if not period.endswith("y") or not period[:-1].isdigit():
        raise ValueError(f"Unsupported current-constituent period: {period}")

    as_of = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today).normalize()
    chart_start = (as_of - pd.DateOffset(years=int(period[:-1]))).normalize()
    warmup_days = max(int(warmup_bars * 2), 365)
    download_start = (chart_start - pd.Timedelta(days=warmup_days)).normalize()
    download_end = (as_of + pd.Timedelta(days=1)).normalize()
    return chart_start, download_start, download_end


def get_membership_universe(
    intervals: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp
) -> List[str]:
    """Return tickers with any active S&P 500 interval overlapping the date window."""
    start_date = pd.Timestamp(start_date).normalize()
    end_date = pd.Timestamp(end_date).normalize()
    overlaps = (
        (intervals['start_date'] <= end_date) &
        (intervals['end_date'].isna() | (intervals['end_date'] >= start_date))
    )
    return sorted(intervals.loc[overlaps, 'ticker'].dropna().unique().tolist())


def build_active_membership_mask(
    intervals: pd.DataFrame,
    index: pd.Index,
    tickers: List[str]
) -> pd.DataFrame:
    """Build date x ticker active-membership mask from start/end intervals."""
    columns = _clean_tickers(list(tickers), dedupe_alphabet=False)
    out = pd.DataFrame(False, index=index, columns=columns)
    if out.empty:
        return out

    normalized_index = pd.DatetimeIndex(pd.to_datetime(index).normalize())
    intervals = intervals[intervals['ticker'].isin(columns)]

    for row in intervals.itertuples(index=False):
        active = normalized_index >= row.start_date
        if pd.notna(row.end_date):
            active &= normalized_index <= row.end_date
        out.loc[active, row.ticker] = True

    return out


def summarize_membership_source(intervals: pd.DataFrame) -> Dict[str, Any]:
    """Summarize experimental historical membership source coverage."""
    dated_ends = intervals['end_date'].dropna()
    return {
        'source': HISTORICAL_MEMBERSHIP_SOURCE,
        'start': intervals['start_date'].min(),
        'last_change': max(intervals['start_date'].max(), dated_ends.max()) if not dated_ends.empty else intervals['start_date'].max(),
        'intervals': len(intervals),
        'unique_tickers': intervals['ticker'].nunique(),
        'open_intervals': int(intervals['end_date'].isna().sum()),
    }


@st.cache_data(ttl=86400, show_spinner=False)
def get_sp500_tickers() -> List[str]:
    """Fetch S&P 500 tickers with robust fallback chain."""
    # 1) GitHub dataset (most reliable)
    try:
        gh_url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
        df = pd.read_csv(gh_url)
        tickers = df['Symbol'].dropna().astype(str).tolist()
        if len(tickers) >= 400:
            return _clean_tickers(tickers)
    except Exception:
        pass

    # 2) Wikipedia
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        tables = pd.read_html(
            url,
            storage_options={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        for tbl in tables:
            if 'Symbol' in tbl.columns:
                tickers = tbl['Symbol'].dropna().astype(str).tolist()
                if len(tickers) >= 400:
                    return _clean_tickers(tickers)
    except Exception:
        pass

    raise RuntimeError("Could not fetch S&P 500 tickers from any source!")


def extract_wide_dataframe(df: pd.DataFrame, column: str, tickers: List[str] = None) -> pd.DataFrame:
    """Extract a wide DataFrame for a single OHLC field from yfinance output."""
    if df is None or df.empty:
        raise ValueError("DataFrame is empty or None")

    if not isinstance(df.columns, pd.MultiIndex):
        if column in df.columns:
            out = df[[column]].copy()
            if tickers and len(tickers) == 1:
                out = out.rename(columns={column: tickers[0]})
            return out
        raise KeyError(f"Column '{column}' not found")

    level0 = df.columns.get_level_values(0)
    level1 = df.columns.get_level_values(1)

    if column in level0:
        result = df.xs(column, axis=1, level=0)
        if isinstance(result, pd.Series):
            result = result.to_frame()
        result.columns = [_to_yahoo_ticker(c) for c in result.columns]
        return result

    if column in level1:
        result = df.xs(column, axis=1, level=1)
        if isinstance(result, pd.Series):
            result = result.to_frame()
        result.columns = [_to_yahoo_ticker(c) for c in result.columns]
        return result

    raise KeyError(f"Column '{column}' not found in MultiIndex")


def _normalize_price_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLC frame index and collapse duplicate ticker columns."""
    if df.empty:
        return df
    out = df.copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index).tz_localize(None).normalize())
    out.columns = [_to_yahoo_ticker(c) for c in out.columns]
    out = out.sort_index()
    if out.columns.duplicated().any():
        out = out.T.groupby(level=0).first().T
    return out


def _stooq_symbol(ticker: str) -> str:
    """Convert a Yahoo-style ticker to Stooq's daily URL symbol."""
    return f"{ticker.lower()}.us"


def fetch_stooq_ohlc(
    ticker: str,
    start: pd.Timestamp,
    end: pd.Timestamp
) -> Dict[str, pd.DataFrame]:
    """Fetch daily OHLC from Stooq for one residual failed ticker."""
    symbol = _stooq_symbol(ticker)
    d1 = pd.Timestamp(start).strftime("%Y%m%d")
    d2 = (pd.Timestamp(end) - pd.Timedelta(days=1)).strftime("%Y%m%d")
    url = f"{STOOQ_DAILY_URL}?s={symbol}&d1={d1}&d2={d2}&i=d"
    df = pd.read_csv(url)
    required = {'Date', 'High', 'Low', 'Close'}
    if df.empty or not required.issubset(df.columns):
        raise ValueError(f"No Stooq OHLC returned for {ticker}")

    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']).set_index('Date').sort_index()
    ticker = _to_yahoo_ticker(ticker)
    return {
        'High': pd.to_numeric(df['High'], errors='coerce').rename(ticker).to_frame(),
        'Low': pd.to_numeric(df['Low'], errors='coerce').rename(ticker).to_frame(),
        'Close': pd.to_numeric(df['Close'], errors='coerce').rename(ticker).to_frame(),
    }


def merge_fallback_ohlc(
    base_ohlc: Dict[str, pd.DataFrame],
    fallback_ohlc: Dict[str, pd.DataFrame]
) -> Dict[str, pd.DataFrame]:
    """Fill missing OHLC cells from a fallback source without overwriting Yahoo data."""
    merged = {field: frame.copy() for field, frame in base_ohlc.items()}
    for field, fallback in fallback_ohlc.items():
        fallback = _normalize_price_frame(fallback)
        if field not in merged or merged[field].empty:
            merged[field] = fallback
            continue

        base = merged[field]
        combined_index = base.index.union(fallback.index).sort_values()
        base = base.reindex(combined_index)
        fallback = fallback.reindex(combined_index)
        for ticker in fallback.columns:
            existing = base[ticker] if ticker in base.columns else pd.Series(index=combined_index, dtype=float)
            base[ticker] = existing.combine_first(fallback[ticker])
        merged[field] = base

    return merged


@st.cache_data(ttl=3600, show_spinner=False)
def download_data_chunked(
    tickers: List[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    chunk_size: int = CHUNK_SIZE
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Download OHLC data in chunks."""
    clean_tickers = _clean_tickers(tickers, dedupe_alphabet=False)
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()

    all_close = []
    all_high = []
    all_low = []
    yahoo_failed_tickers = []

    n_chunks = (len(clean_tickers) + chunk_size - 1) // chunk_size
    progress_bar = st.progress(0, text="Downloading data...")

    for i in range(0, len(clean_tickers), chunk_size):
        chunk = clean_tickers[i:i + chunk_size]
        chunk_num = i // chunk_size + 1
        progress_bar.progress(chunk_num / n_chunks, text=f"Downloading chunk {chunk_num}/{n_chunks}...")

        try:
            data = yf.download(
                chunk,
                start=start.strftime("%Y-%m-%d"),
                end=end.strftime("%Y-%m-%d"),
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True
            )

            if data is None or data.empty:
                yahoo_failed_tickers.extend(chunk)
                continue

            try:
                close_chunk = _normalize_price_frame(extract_wide_dataframe(data, 'Close', chunk))
                high_chunk = _normalize_price_frame(extract_wide_dataframe(data, 'High', chunk))
                low_chunk = _normalize_price_frame(extract_wide_dataframe(data, 'Low', chunk))

                all_close.append(close_chunk)
                all_high.append(high_chunk)
                all_low.append(low_chunk)

                downloaded = set(close_chunk.columns) & set(high_chunk.columns) & set(low_chunk.columns)
                yahoo_failed_tickers.extend([t for t in chunk if t not in downloaded])
            except Exception:
                yahoo_failed_tickers.extend(chunk)

        except Exception:
            yahoo_failed_tickers.extend(chunk)

        if chunk_num < n_chunks:
            time.sleep(0.3)

    progress_bar.empty()

    if not all_close:
        raise RuntimeError("No data downloaded successfully!")

    close_df = _normalize_price_frame(pd.concat(all_close, axis=1))
    high_df = _normalize_price_frame(pd.concat(all_high, axis=1))
    low_df = _normalize_price_frame(pd.concat(all_low, axis=1))

    yahoo_common = sorted(set(close_df.columns) & set(high_df.columns) & set(low_df.columns))
    yahoo_all_missing = [
        t for t in yahoo_common
        if close_df[t].isna().all() or high_df[t].isna().all() or low_df[t].isna().all()
    ]
    yahoo_failed_all = sorted(set(yahoo_failed_tickers) | set(yahoo_all_missing))
    stooq_candidates = yahoo_failed_all
    stooq_success = []
    stooq_failed = []

    for ticker in stooq_candidates:
        try:
            fallback = fetch_stooq_ohlc(ticker, start, end)
            ohlc = merge_fallback_ohlc(
                {'High': high_df, 'Low': low_df, 'Close': close_df},
                fallback
            )
            high_df, low_df, close_df = ohlc['High'], ohlc['Low'], ohlc['Close']
            stooq_success.append(ticker)
        except Exception:
            stooq_failed.append(ticker)

    common_tickers = sorted(set(close_df.columns) & set(high_df.columns) & set(low_df.columns))
    all_missing_tickers = [
        t for t in common_tickers
        if close_df[t].isna().all() or high_df[t].isna().all() or low_df[t].isna().all()
    ]

    if all_missing_tickers:
        close_df = close_df.drop(columns=all_missing_tickers, errors='ignore')
        high_df = high_df.drop(columns=all_missing_tickers, errors='ignore')
        low_df = low_df.drop(columns=all_missing_tickers, errors='ignore')

    common_tickers = sorted(set(close_df.columns) & set(high_df.columns) & set(low_df.columns))
    close_df = close_df[common_tickers]
    high_df = high_df[common_tickers]
    low_df = low_df[common_tickers]

    valid_ohlc_mask = high_df.notna() & low_df.notna() & close_df.notna()
    missing_counts = (~valid_ohlc_mask).sum(axis=0)
    partial_history_tickers = sorted(missing_counts[missing_counts > 0].index.tolist())

    close_df = close_df.ffill()
    high_df = high_df.ffill()
    low_df = low_df.ffill()

    ohlc_dict = {'High': high_df, 'Low': low_df, 'Close': close_df, 'ValidOHLC': valid_ohlc_mask}

    stats = {
        'requested': len(clean_tickers),
        'yahoo_loaded': len(clean_tickers) - len(yahoo_failed_all),
        'yahoo_failed': len(yahoo_failed_all),
        'yahoo_all_missing': len(yahoo_all_missing),
        'stooq_attempted': len(stooq_candidates),
        'stooq_filled': len(stooq_success),
        'stooq_failed': len(stooq_failed),
        'all_missing_after_fallback': len(all_missing_tickers),
        'partial_history_kept': len(partial_history_tickers),
        'final_count': len(common_tickers),
        'yahoo_failed_tickers': yahoo_failed_all,
        'stooq_filled_tickers': sorted(stooq_success),
        'stooq_failed_tickers': sorted(stooq_failed),
        'all_missing_after_fallback_tickers': sorted(all_missing_tickers),
        'partial_history_tickers': partial_history_tickers,
    }

    return close_df, ohlc_dict, stats


@st.cache_data(ttl=3600, show_spinner=False)
def get_index_close(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Download and extract index close series."""
    df = yf.download(
        symbol,
        start=pd.Timestamp(start).strftime("%Y-%m-%d"),
        end=pd.Timestamp(end).strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {symbol}")

    s = None
    if not isinstance(df.columns, pd.MultiIndex):
        for col in ['Close', 'Adj Close']:
            if col in df.columns:
                s = df[col]
                break
        if s is None:
            s = df.select_dtypes(include=[np.number]).iloc[:, 0]
    else:
        for level_col in ['Close', 'Adj Close']:
            try:
                if level_col in df.columns.get_level_values(0):
                    tmp = df.xs(level_col, axis=1, level=0)
                    s = tmp.iloc[:, 0] if isinstance(tmp, pd.DataFrame) else tmp
                    break
            except:
                continue
        if s is None:
            s = df.select_dtypes(include=[np.number]).iloc[:, 0]

    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]

    s = pd.to_numeric(s, errors='coerce').dropna()
    s.index = pd.DatetimeIndex(pd.to_datetime(s.index).tz_localize(None).normalize())
    s.name = symbol
    return s


# -----------------------------------------------------------------------------
# Calculation Functions
# -----------------------------------------------------------------------------
def wilder_atr(
    high_df: pd.DataFrame,
    low_df: pd.DataFrame,
    close_df: pd.DataFrame,
    period: int
) -> pd.DataFrame:
    """Calculate Welles Wilder's ATR."""
    common_tickers = list(set(high_df.columns) & set(low_df.columns) & set(close_df.columns))
    high_df = high_df[common_tickers]
    low_df = low_df[common_tickers]
    close_df = close_df[common_tickers]

    atr_dict = {}

    for ticker in common_tickers:
        try:
            H = high_df[ticker].values.astype(float)
            L = low_df[ticker].values.astype(float)
            C = close_df[ticker].values.astype(float)

            prevC = np.roll(C, 1)
            prevC[0] = np.nan

            tr1 = H - L
            tr2 = np.abs(H - prevC)
            tr3 = np.abs(L - prevC)
            tr = np.maximum(np.maximum(tr1, tr2), tr3)

            atr_vals = np.full_like(tr, np.nan)
            valid_mask = np.isfinite(tr)
            valid_indices = np.where(valid_mask)[0]

            if len(valid_indices) >= period:
                seed_start = valid_indices[0]
                seed_end = seed_start + period

                if seed_end <= len(tr):
                    seed_values = tr[seed_start:seed_end]
                    if np.all(np.isfinite(seed_values)):
                        seed = np.mean(seed_values)
                        atr_vals[seed_end - 1] = seed

                        for i in range(seed_end, len(tr)):
                            if np.isfinite(tr[i]) and np.isfinite(atr_vals[i-1]):
                                atr_vals[i] = (atr_vals[i-1] * (period - 1) + tr[i]) / period
                            elif np.isfinite(atr_vals[i-1]):
                                atr_vals[i] = atr_vals[i-1]

            atr_dict[ticker] = atr_vals
        except Exception:
            pass

    atr_df = pd.DataFrame(atr_dict, index=close_df.index)
    atr_df = atr_df.replace(0, np.nan)
    return atr_df


def calculate_macdv(
    close_df: pd.DataFrame,
    atr_df: pd.DataFrame,
    short_window: int,
    long_window: int,
    signal_window: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate MACD-V per paper."""
    common_idx = close_df.index.intersection(atr_df.index)
    common_cols = list(set(close_df.columns) & set(atr_df.columns))

    close_aligned = close_df.loc[common_idx, common_cols]
    atr_aligned = atr_df.loc[common_idx, common_cols]

    ema_short = close_aligned.ewm(span=short_window, adjust=False).mean()
    ema_long = close_aligned.ewm(span=long_window, adjust=False).mean()

    macd_diff = ema_short - ema_long
    atr_safe = atr_aligned.replace(0, np.nan)
    macdv = (macd_diff / atr_safe) * 100.0

    macdv_signal = macdv.ewm(span=signal_window, adjust=False).mean()
    macdv_hist = macdv - macdv_signal

    return macdv, macdv_signal, macdv_hist


def calculate_macdv_breadth(
    macdv: pd.DataFrame,
    macdv_signal: pd.DataFrame,
    macdv_hist: pd.DataFrame,
    extreme_threshold: float,
    strong_threshold: float,
    hist_ob_threshold: float,
    hist_os_threshold: float,
    active_mask: pd.DataFrame = None,
    valid_ohlc_mask: pd.DataFrame = None
) -> pd.DataFrame:
    """Calculate breadth metrics per paper framework."""
    common_idx = macdv.index.intersection(macdv_signal.index).intersection(macdv_hist.index)
    common_cols = sorted(set(macdv.columns) & set(macdv_signal.columns) & set(macdv_hist.columns))

    macdv = macdv.loc[common_idx, common_cols]
    macdv_signal = macdv_signal.loc[common_idx, common_cols]
    macdv_hist = macdv_hist.loc[common_idx, common_cols]

    if active_mask is None:
        active = pd.DataFrame(True, index=common_idx, columns=common_cols)
    else:
        active = active_mask.reindex(index=common_idx, columns=common_cols, fill_value=False).astype(bool)

    if valid_ohlc_mask is None:
        valid_prices = pd.DataFrame(True, index=common_idx, columns=common_cols)
    else:
        valid_prices = valid_ohlc_mask.reindex(index=common_idx, columns=common_cols, fill_value=False).astype(bool)

    valid_signal = macdv.notna() & macdv_signal.notna() & macdv_hist.notna()
    eligible = active & valid_prices & valid_signal

    active_total = active.sum(axis=1)
    price_valid_total = (active & valid_prices).sum(axis=1)
    denominator = eligible.sum(axis=1)
    denominator_nonzero = denominator.replace(0, np.nan)

    bullish = (macdv > macdv_signal)
    bearish = (macdv < macdv_signal)

    extreme_bull = (macdv > extreme_threshold)
    strong_bull = (macdv > strong_threshold) & (macdv <= extreme_threshold)
    weak = (macdv >= -strong_threshold) & (macdv <= strong_threshold)
    strong_bear = (macdv < -strong_threshold) & (macdv >= -extreme_threshold)
    extreme_bear = (macdv < -extreme_threshold)

    hist_ob = (macdv_hist > hist_ob_threshold)
    hist_os = (macdv_hist < hist_os_threshold)

    out = pd.DataFrame(index=macdv.index)

    out['ActiveConstituents'] = active_total
    out['PriceValidConstituents'] = price_valid_total
    out['BreadthDenominator'] = denominator
    out['PriceCoveragePct'] = price_valid_total / active_total.replace(0, np.nan) * 100
    out['SignalCoveragePct'] = denominator / active_total.replace(0, np.nan) * 100

    out['MacBull'] = (bullish & eligible).sum(axis=1)
    out['MacBear'] = (bearish & eligible).sum(axis=1)
    out['MacBull%'] = out['MacBull'] / denominator_nonzero * 100
    out['MacBear%'] = out['MacBear'] / denominator_nonzero * 100
    out['MacBullBear%'] = out['MacBull%'] / out['MacBear%'].replace(0, np.nan)

    out['ExtremeBull'] = (extreme_bull & eligible).sum(axis=1)
    out['StrongBull'] = (strong_bull & eligible).sum(axis=1)
    out['WeakMomentum'] = (weak & eligible).sum(axis=1)
    out['StrongBear'] = (strong_bear & eligible).sum(axis=1)
    out['ExtremeBear'] = (extreme_bear & eligible).sum(axis=1)

    out['ExtremeBull%'] = out['ExtremeBull'] / denominator_nonzero * 100
    out['StrongBull%'] = out['StrongBull'] / denominator_nonzero * 100
    out['WeakMomentum%'] = out['WeakMomentum'] / denominator_nonzero * 100
    out['StrongBear%'] = out['StrongBear'] / denominator_nonzero * 100
    out['ExtremeBear%'] = out['ExtremeBear'] / denominator_nonzero * 100

    out['NetMomentum'] = (
        (out['ExtremeBull%'] * 2 + out['StrongBull%']) -
        (out['ExtremeBear%'] * 2 + out['StrongBear%'])
    )

    out['HistogramOB%'] = (hist_ob & eligible).sum(axis=1) / denominator_nonzero * 100
    out['HistogramOS%'] = (hist_os & eligible).sum(axis=1) / denominator_nonzero * 100

    return out


def add_trend_regime(
    spx_close: pd.Series,
    breadth_df: pd.DataFrame,
    ema_short: int,
    ema_mid1: int,
    ema_mid2: int,
    ema_long: int
) -> pd.DataFrame:
    """Add trend regime classification."""
    if isinstance(spx_close, pd.DataFrame):
        if 'Close' in spx_close.columns:
            spx_close = spx_close['Close']
        else:
            spx_close = spx_close.iloc[:, 0]

    ema20 = spx_close.ewm(span=ema_short, adjust=False).mean()
    ema50 = spx_close.ewm(span=ema_mid1, adjust=False).mean()
    ema100 = spx_close.ewm(span=ema_mid2, adjust=False).mean()
    ema200 = spx_close.ewm(span=ema_long, adjust=False).mean()

    common_idx = breadth_df.index.intersection(spx_close.index)

    spx_aligned = spx_close.reindex(common_idx).ffill()
    ema20_aligned = ema20.reindex(common_idx).ffill()
    ema50_aligned = ema50.reindex(common_idx).ffill()
    ema100_aligned = ema100.reindex(common_idx).ffill()
    ema200_aligned = ema200.reindex(common_idx).ffill()

    c = spx_aligned
    e50 = ema50_aligned
    e200 = ema200_aligned

    conditions = [
        (c > e50) & (e50 > e200),
        (e50 > e200) & (c <= e50) & (c >= e200),
        (c > e200) & (e50 < e200),
        (c > e50) & (c < e200) & (e50 < e200),
        (c < e50) & (e50 < e200),
        (e50 > e200) & (c < e200),
    ]

    choices = [
        'Stage2_Bull',
        'Stage3_Weakness',
        'Stage1_Recovery',
        'Stage6_BearRally',
        'Stage5_Bear',
        'Stage4_EarlyBear',
    ]

    regime = pd.Series(
        np.select(conditions, choices, default='Undefined'),
        index=common_idx,
        dtype=object
    )

    breadth_df = breadth_df.reindex(common_idx)
    breadth_df['TrendRegime'] = regime
    breadth_df['SPX_Close'] = spx_aligned
    breadth_df['EMA20'] = ema20_aligned
    breadth_df['EMA50'] = ema50_aligned
    breadth_df['EMA100'] = ema100_aligned
    breadth_df['EMA200'] = ema200_aligned

    return breadth_df


# -----------------------------------------------------------------------------
# Visualization
# -----------------------------------------------------------------------------
def create_regime_shapes(
    breadth_df: pd.DataFrame,
    y_min: float,
    y_max: float
) -> List[Dict]:
    """Create Plotly shape rectangles for regime background bands."""
    shapes = []
    regime = breadth_df['TrendRegime']

    regime_changes = regime != regime.shift(1)
    change_indices = regime_changes[regime_changes].index.tolist()

    if len(change_indices) == 0 or change_indices[0] != regime.index[0]:
        change_indices = [regime.index[0]] + change_indices
    change_indices.append(regime.index[-1])

    for i in range(len(change_indices) - 1):
        start_date = change_indices[i]
        end_date = change_indices[i + 1]
        current_regime = regime.loc[start_date]

        if current_regime in REGIME_COLORS:
            shapes.append({
                'type': 'rect',
                'xref': 'x',
                'yref': 'y',
                'x0': start_date,
                'x1': end_date,
                'y0': y_min,
                'y1': y_max,
                'fillcolor': REGIME_COLORS[current_regime],
                'line': {'width': 0},
                'layer': 'below'
            })

    return shapes


def create_comprehensive_plot(
    breadth_df: pd.DataFrame,
    show_regime_bands: bool,
    show_emas: bool,
    show_annotations: bool
) -> go.Figure:
    """Create interactive multi-panel Plotly figure."""
    fig = make_subplots(
        rows=6, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.22, 0.14, 0.14, 0.14, 0.14, 0.14],
        subplot_titles=(
            'S&P 500 with Trend EMAs & Regime Bands',
            'MACD-V Bull% vs Bear%',
            'Bull/Bear Ratio (Log Scale)',
            'Momentum Strength Distribution',
            'Net Momentum Indicator',
            'Histogram Breadth (OB/OS %)'
        )
    )

    idx = breadth_df.index

    # Panel 1: SPX + EMAs
    fig.add_trace(
        go.Scatter(
            x=idx, y=breadth_df['SPX_Close'],
            name='S&P 500',
            line=dict(color='black', width=2),
            legendgroup='spx'
        ),
        row=1, col=1
    )

    if show_emas:
        ema_configs = [
            ('EMA20', '20 EMA', 'rgba(128, 128, 128, 0.7)'),
            ('EMA50', '50 EMA', 'blue'),
            ('EMA100', '100 EMA', 'purple'),
            ('EMA200', '200 EMA', 'red'),
        ]
        for col, name, color in ema_configs:
            fig.add_trace(
                go.Scatter(
                    x=idx, y=breadth_df[col],
                    name=name,
                    line=dict(color=color, width=1),
                    legendgroup='emas'
                ),
                row=1, col=1
            )

    # Panel 2: Bull% vs Bear%
    fig.add_trace(
        go.Scatter(
            x=idx, y=breadth_df['MacBull%'],
            name='Bull%',
            fill='tozeroy',
            line=dict(color='green'),
            fillcolor='rgba(0, 255, 0, 0.3)'
        ),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=idx, y=breadth_df['MacBear%'],
            name='Bear%',
            fill='tozeroy',
            line=dict(color='red'),
            fillcolor='rgba(255, 0, 0, 0.3)'
        ),
        row=2, col=1
    )

    # Panel 3: Bull/Bear Ratio (Log Scale)
    ratio = breadth_df['MacBullBear%'].copy()
    ratio = ratio.replace([np.inf, -np.inf], np.nan)
    ratio = ratio.clip(lower=0.01)

    fig.add_trace(
        go.Scatter(
            x=idx, y=ratio,
            name='Bull/Bear Ratio',
            line=dict(color='purple', width=2)
        ),
        row=3, col=1
    )

    fig.add_shape(
        type='line',
        x0=idx.min(), x1=idx.max(),
        y0=1, y1=1,
        line=dict(color='gray', width=2, dash='dash'),
        xref='x3', yref='y3'
    )

    # Panel 4: Momentum Strength Distribution
    momentum_data = [
        ('ExtremeBull%', 'Extreme Bull', 'darkgreen'),
        ('StrongBull%', 'Strong Bull', 'lightgreen'),
        ('WeakMomentum%', 'Weak/Neutral', 'gold'),
        ('StrongBear%', 'Strong Bear', 'lightcoral'),
        ('ExtremeBear%', 'Extreme Bear', 'darkred'),
    ]
    for col, name, color in momentum_data:
        fig.add_trace(
            go.Scatter(
                x=idx, y=breadth_df[col],
                name=name,
                stackgroup='momentum',
                fillcolor=color,
                line=dict(width=0.5, color=color)
            ),
            row=4, col=1
        )

    # Panel 5: Net Momentum
    fig.add_trace(
        go.Scatter(
            x=idx, y=breadth_df['NetMomentum'],
            name='Net Momentum',
            line=dict(color='blue', width=2)
        ),
        row=5, col=1
    )

    for y_val, color, dash in [(0, 'gray', 'dash'), (25, 'green', 'dot'), (-25, 'red', 'dot')]:
        fig.add_shape(
            type='line',
            x0=idx.min(), x1=idx.max(),
            y0=y_val, y1=y_val,
            line=dict(color=color, width=1, dash=dash),
            xref='x5', yref='y5'
        )

    # Panel 6: Histogram OB/OS
    fig.add_trace(
        go.Scatter(
            x=idx, y=breadth_df['HistogramOB%'],
            name='Histogram OB%',
            fill='tozeroy',
            line=dict(color='darkorange', width=2),
            fillcolor='rgba(255, 165, 0, 0.4)'
        ),
        row=6, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=idx, y=breadth_df['HistogramOS%'],
            name='Histogram OS%',
            fill='tozeroy',
            line=dict(color='darkcyan', width=2),
            fillcolor='rgba(0, 206, 209, 0.4)'
        ),
        row=6, col=1
    )

    # Regime shapes
    all_shapes = list(fig.layout.shapes) if fig.layout.shapes else []

    if show_regime_bands:
        spx_min = breadth_df['SPX_Close'].min() * 0.95
        spx_max = breadth_df['SPX_Close'].max() * 1.05
        regime_shapes = create_regime_shapes(breadth_df, spx_min, spx_max)
        all_shapes = regime_shapes + all_shapes

    # Layout
    fig.update_layout(
        height=1200,
        title_text='MACD-V',
        showlegend=True,
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='center',
            x=0.5,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='lightgray',
            borderwidth=1
        ),
        hovermode='x unified',
        shapes=all_shapes,
        margin=dict(t=100, b=60, l=80, r=80)
    )

    # Y-axis configs
    fig.update_yaxes(title_text='Price', row=1, col=1)
    fig.update_yaxes(title_text='%', range=[0, 100], row=2, col=1)
    fig.update_yaxes(
        type='log',
        title_text='Ratio (log)',
        tickvals=[0.1, 0.2, 0.5, 1, 2, 5, 10],
        ticktext=['0.1', '0.2', '0.5', '1', '2', '5', '10'],
        row=3, col=1
    )
    fig.update_yaxes(title_text='%', range=[0, 100], row=4, col=1)
    fig.update_yaxes(title_text='Score', row=5, col=1)
    fig.update_yaxes(
        title_text='%',
        rangemode='tozero',
        tickformat='.0f',
        ticks='outside',
        tickmode='auto',
        nticks=6,
        row=6, col=1
    )

    fig.update_xaxes(title_text='Date', row=6, col=1)

    return fig


# -----------------------------------------------------------------------------
# Main App
# -----------------------------------------------------------------------------
def main():
    # Fetch current production universe
    with st.spinner("Fetching current S&P 500 constituents..."):
        try:
            tickers = get_sp500_tickers()
            chart_start, download_start, download_end = resolve_current_period_window(PERIOD, WARMUP_BARS)
            chart_end = download_end - pd.Timedelta(days=1)
            if not tickers:
                raise RuntimeError("No current S&P 500 constituents loaded")
            st.sidebar.success(f"Loaded {len(tickers)} current tickers")
        except Exception as e:
            st.error(f"Failed to fetch current S&P 500 constituents: {e}")
            st.stop()

    # Download data
    with st.spinner("Downloading market data..."):
        try:
            close_df, ohlc_dict, stats = download_data_chunked(tickers, download_start, download_end)
        except Exception as e:
            st.error(f"Failed to download data: {e}")
            st.stop()

    # Download SPX
    with st.spinner("Downloading S&P 500 index..."):
        try:
            spx_close = get_index_close('^GSPC', download_start, download_end)
        except Exception as e:
            st.error(f"Failed to download SPX: {e}")
            st.stop()

    # Calculate ATR
    with st.spinner("Calculating indicators..."):
        atr_df = wilder_atr(
            ohlc_dict['High'],
            ohlc_dict['Low'],
            ohlc_dict['Close'],
            ATR_WIN
        )

        # MACD-V uses the pre-chart download window for indicator warmup.
        macdv_all, macdv_signal_all, macdv_hist_all = calculate_macdv(
            close_df,
            atr_df,
            EMA_SHORT,
            EMA_LONG,
            SIG_WIN
        )
        macdv = macdv_all.loc[macdv_all.index >= chart_start]
        macdv_signal = macdv_signal_all.loc[macdv_signal_all.index >= chart_start]
        macdv_hist = macdv_hist_all.loc[macdv_hist_all.index >= chart_start]

        valid_ohlc_mask = ohlc_dict['ValidOHLC'].reindex(
            index=macdv.index,
            columns=macdv.columns,
            fill_value=False
        )

        # Breadth
        breadth_df = calculate_macdv_breadth(
            macdv, macdv_signal, macdv_hist,
            EXTREME_THRESHOLD,
            STRONG_THRESHOLD,
            HISTOGRAM_OB_THRESHOLD,
            HISTOGRAM_OS_THRESHOLD,
            valid_ohlc_mask=valid_ohlc_mask
        )

        # Align SPX and add regime
        common_idx = breadth_df.index.intersection(spx_close.index)
        spx_aligned = spx_close.reindex(common_idx).ffill()
        breadth_df = breadth_df.reindex(common_idx)

        breadth_df = add_trend_regime(
            spx_aligned, breadth_df,
            EMA_20, EMA_50, EMA_100, EMA_200
        )

    if breadth_df.empty:
        st.error("No breadth data could be calculated for the selected period.")
        st.stop()

    # Display stats
    last = breadth_df.iloc[-1]
    latest_effective_coverage = last['BreadthDenominator'] / len(tickers) * 100
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Current Universe", len(tickers))
    with col2:
        st.metric("Breadth Denominator", int(last['BreadthDenominator']))
    with col3:
        st.metric("Universe Coverage", f"{latest_effective_coverage:.1f}%")
    with col4:
        st.metric("Data Points", len(breadth_df))
    with col5:
        st.metric("Current Regime", breadth_df['TrendRegime'].iloc[-1])

    # Create and display chart
    fig = create_comprehensive_plot(breadth_df, show_regime_bands, show_emas, show_annotations)
    st.plotly_chart(fig, use_container_width=True)

    # Current State Summary
    st.subheader("Current Market State")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Breadth**")
        st.write(f"Current Universe: {len(tickers)}")
        st.write(f"Breadth Denominator: {int(last['BreadthDenominator'])}")
        st.write(f"Universe Coverage: {latest_effective_coverage:.2f}%")
        st.write(f"Bull%: {last['MacBull%']:.2f}%")
        st.write(f"Bear%: {last['MacBear%']:.2f}%")
        st.write(f"Bull/Bear Ratio: {last['MacBullBear%']:.2f}")

    with col2:
        st.markdown("**Momentum Distribution**")
        st.write(f"Extreme Bull: {last['ExtremeBull%']:.2f}%")
        st.write(f"Strong Bull: {last['StrongBull%']:.2f}%")
        st.write(f"Weak/Neutral: {last['WeakMomentum%']:.2f}%")
        st.write(f"Strong Bear: {last['StrongBear%']:.2f}%")
        st.write(f"Extreme Bear: {last['ExtremeBear%']:.2f}%")

    with col3:
        st.markdown("**Indicators**")
        st.write(f"Net Momentum: {last['NetMomentum']:.2f}")
        st.write(f"Histogram OB%: {last['HistogramOB%']:.2f}%")
        st.write(f"Histogram OS%: {last['HistogramOS%']:.2f}%")
        st.write(f"SPX Close: {last['SPX_Close']:,.2f}")

    # Regime Distribution
    with st.expander("Regime Distribution"):
        regime_counts = breadth_df['TrendRegime'].value_counts()
        regime_pct = (regime_counts / len(breadth_df) * 100).round(1)
        regime_summary = pd.DataFrame({
            'Days': regime_counts,
            'Percentage': regime_pct.astype(str) + '%'
        })
        st.dataframe(regime_summary, use_container_width=True)

    # Raw data
    with st.expander("Raw Breadth Data"):
        st.dataframe(breadth_df.tail(20), use_container_width=True)


if __name__ == "__main__":
    main()
