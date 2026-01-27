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

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Tuple, List, Optional, Dict, Any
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
    "3Y": "3y",
    "5Y": "5y",
    "10Y": "10y",
    "Max": "max"
}
selected_period_label = st.sidebar.selectbox(
    "Data Period",
    options=list(period_options.keys()),
    index=2,  # Default: 5Y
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
MAX_NA_THRESHOLD = 100
PROBLEMATIC_TICKERS = ['BRK-B', 'BF-B']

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
- Wilder smoothing is used for ATR (alpha = 1/period, not 2/(period+1)).
- S&P 500 constituents are fetched from multiple sources with fallback chain.
    """)

# -----------------------------------------------------------------------------
# Data Fetching Functions
# -----------------------------------------------------------------------------
def _clean_tickers(tickers: List[str], dedupe_alphabet: bool = True) -> List[str]:
    """Clean ticker symbols for Yahoo Finance compatibility."""
    tickers = [str(t).strip().replace('.', '-') for t in tickers if pd.notna(t)]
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


@st.cache_data(ttl=86400, show_spinner=False)
def get_sp500_tickers() -> List[str]:
    """Fetch S&P 500 tickers with robust fallback chain."""
    # 1) GitHub dataset (most reliable)
    try:
        gh_url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
        df = pd.read_csv(gh_url, timeout=15)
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


def extract_wide_dataframe(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Extract a wide DataFrame for a single OHLC field from yfinance output."""
    if df is None or df.empty:
        raise ValueError("DataFrame is empty or None")

    if not isinstance(df.columns, pd.MultiIndex):
        if column in df.columns:
            return df[[column]].copy()
        raise KeyError(f"Column '{column}' not found")

    level0 = df.columns.get_level_values(0)
    level1 = df.columns.get_level_values(1)

    if column in level0:
        result = df.xs(column, axis=1, level=0)
        if isinstance(result, pd.Series):
            result = result.to_frame()
        return result

    if column in level1:
        result = df.xs(column, axis=1, level=1)
        if isinstance(result, pd.Series):
            result = result.to_frame()
        return result

    raise KeyError(f"Column '{column}' not found in MultiIndex")


@st.cache_data(ttl=3600, show_spinner=False)
def download_data_chunked(
    tickers: List[str],
    period: str,
    chunk_size: int = CHUNK_SIZE,
    max_na_threshold: int = MAX_NA_THRESHOLD
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Download OHLC data in chunks."""
    problematics = set(t.replace('.', '-') for t in PROBLEMATIC_TICKERS)
    clean_tickers = [t for t in tickers if t not in problematics]

    all_close = []
    all_high = []
    all_low = []
    failed_tickers = []

    n_chunks = (len(clean_tickers) + chunk_size - 1) // chunk_size
    progress_bar = st.progress(0, text="Downloading data...")

    for i in range(0, len(clean_tickers), chunk_size):
        chunk = clean_tickers[i:i + chunk_size]
        chunk_num = i // chunk_size + 1
        progress_bar.progress(chunk_num / n_chunks, text=f"Downloading chunk {chunk_num}/{n_chunks}...")

        try:
            data = yf.download(
                chunk,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True
            )

            if data is None or data.empty:
                failed_tickers.extend(chunk)
                continue

            try:
                close_chunk = extract_wide_dataframe(data, 'Close')
                high_chunk = extract_wide_dataframe(data, 'High')
                low_chunk = extract_wide_dataframe(data, 'Low')

                all_close.append(close_chunk)
                all_high.append(high_chunk)
                all_low.append(low_chunk)
            except Exception:
                failed_tickers.extend(chunk)

        except Exception:
            failed_tickers.extend(chunk)

        if chunk_num < n_chunks:
            time.sleep(0.3)

    progress_bar.empty()

    if not all_close:
        raise RuntimeError("No data downloaded successfully!")

    close_df = pd.concat(all_close, axis=1)
    high_df = pd.concat(all_high, axis=1)
    low_df = pd.concat(all_low, axis=1)

    # Drop high-NaN tickers
    na_counts = close_df.isna().sum()
    high_na_tickers = na_counts[na_counts > max_na_threshold].index.tolist()

    if high_na_tickers:
        close_df = close_df.drop(columns=high_na_tickers, errors='ignore')
        high_df = high_df.drop(columns=high_na_tickers, errors='ignore')
        low_df = low_df.drop(columns=high_na_tickers, errors='ignore')

    close_df = close_df.ffill().bfill()
    high_df = high_df.ffill().bfill()
    low_df = low_df.ffill().bfill()

    common_tickers = list(set(close_df.columns) & set(high_df.columns) & set(low_df.columns))
    close_df = close_df[common_tickers]
    high_df = high_df[common_tickers]
    low_df = low_df[common_tickers]

    ohlc_dict = {'High': high_df, 'Low': low_df, 'Close': close_df}

    stats = {
        'requested': len(tickers),
        'excluded_problematic': len(tickers) - len(clean_tickers),
        'failed_download': len(failed_tickers),
        'dropped_na': len(high_na_tickers),
        'final_count': len(common_tickers),
    }

    return close_df, ohlc_dict, stats


@st.cache_data(ttl=3600, show_spinner=False)
def get_index_close(symbol: str, period: str) -> pd.Series:
    """Download and extract index close series."""
    df = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False)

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
    hist_os_threshold: float
) -> pd.DataFrame:
    """Calculate breadth metrics per paper framework."""
    total = macdv.shape[1]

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

    out['MacBull'] = bullish.sum(axis=1)
    out['MacBear'] = bearish.sum(axis=1)
    out['MacBull%'] = out['MacBull'] / total * 100
    out['MacBear%'] = out['MacBear'] / total * 100
    out['MacBullBear%'] = out['MacBull%'] / out['MacBear%'].replace(0, np.nan)

    out['ExtremeBull'] = extreme_bull.sum(axis=1)
    out['StrongBull'] = strong_bull.sum(axis=1)
    out['WeakMomentum'] = weak.sum(axis=1)
    out['StrongBear'] = strong_bear.sum(axis=1)
    out['ExtremeBear'] = extreme_bear.sum(axis=1)

    out['ExtremeBull%'] = out['ExtremeBull'] / total * 100
    out['StrongBull%'] = out['StrongBull'] / total * 100
    out['WeakMomentum%'] = out['WeakMomentum'] / total * 100
    out['StrongBear%'] = out['StrongBear'] / total * 100
    out['ExtremeBear%'] = out['ExtremeBear'] / total * 100

    out['NetMomentum'] = (
        (out['ExtremeBull%'] * 2 + out['StrongBull%']) -
        (out['ExtremeBear%'] * 2 + out['StrongBear%'])
    )

    out['HistogramOB%'] = hist_ob.sum(axis=1) / total * 100
    out['HistogramOS%'] = hist_os.sum(axis=1) / total * 100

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
        title_text='MACD-V Market Breadth Dashboard',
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
    # Fetch tickers
    with st.spinner("Fetching S&P 500 constituents..."):
        try:
            tickers = get_sp500_tickers()
            st.sidebar.success(f"Loaded {len(tickers)} tickers")
        except Exception as e:
            st.error(f"Failed to fetch tickers: {e}")
            st.stop()

    # Download data
    with st.spinner("Downloading market data..."):
        try:
            close_df, ohlc_dict, stats = download_data_chunked(tickers, PERIOD)
        except Exception as e:
            st.error(f"Failed to download data: {e}")
            st.stop()

    # Download SPX
    with st.spinner("Downloading S&P 500 index..."):
        try:
            spx_close = get_index_close('^GSPC', PERIOD)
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

        # Warmup trim
        close_trimmed = close_df.iloc[WARMUP_BARS:]
        atr_trimmed = atr_df.iloc[WARMUP_BARS:]

        # MACD-V
        macdv, macdv_signal, macdv_hist = calculate_macdv(
            close_trimmed,
            atr_trimmed,
            EMA_SHORT,
            EMA_LONG,
            SIG_WIN
        )

        # Breadth
        breadth_df = calculate_macdv_breadth(
            macdv, macdv_signal, macdv_hist,
            EXTREME_THRESHOLD,
            STRONG_THRESHOLD,
            HISTOGRAM_OB_THRESHOLD,
            HISTOGRAM_OS_THRESHOLD
        )

        # Align SPX and add regime
        common_idx = breadth_df.index.intersection(spx_close.index)
        spx_aligned = spx_close.reindex(common_idx).ffill().bfill()
        breadth_df = breadth_df.reindex(common_idx).ffill()

        breadth_df = add_trend_regime(
            spx_aligned, breadth_df,
            EMA_20, EMA_50, EMA_100, EMA_200
        )

    # Display stats
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Tickers Analyzed", stats['final_count'])
    with col2:
        st.metric("Data Points", len(breadth_df))
    with col3:
        st.metric("Date Range", f"{breadth_df.index.min().strftime('%Y-%m-%d')} to {breadth_df.index.max().strftime('%Y-%m-%d')}")
    with col4:
        st.metric("Current Regime", breadth_df['TrendRegime'].iloc[-1])

    # Create and display chart
    fig = create_comprehensive_plot(breadth_df, show_regime_bands, show_emas, show_annotations)
    st.plotly_chart(fig, use_container_width=True)

    # Current State Summary
    st.subheader("Current Market State")
    last = breadth_df.iloc[-1]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Breadth**")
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
