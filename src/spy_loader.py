"""Market data loaders for SPY and generic equity/FX tickers.

Downloads daily OHLCV data via yfinance (primary) or the Massive REST API
(fallback), and provides standard derived quantities such as Garman-Klass
variance and log-returns.
"""

from typing import Optional
import warnings
import os
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Daily OHLCV
# ---------------------------------------------------------------------------

def load_spy_daily(
    start: str = "2010-01-01",
    end: str = "2024-12-31",
    ticker: str = "SPY",
) -> pd.DataFrame:
    """Download daily OHLCV data for *ticker* (default SPY).

    Tries yfinance first; falls back to the Massive REST API.

    Parameters
    ----------
    start  : start date string 'YYYY-MM-DD'
    end    : end date string 'YYYY-MM-DD'
    ticker : equity ticker symbol

    Returns
    -------
    DataFrame with columns ['open','high','low','close','volume'] and a
    DatetimeIndex (UTC-naive business days).
    """
    df = _try_yfinance_daily(ticker, start, end)
    if df is not None and len(df) > 0:
        return df

    warnings.warn("yfinance failed; trying Massive API.", UserWarning, stacklevel=2)
    df = _try_massive_daily(ticker, start, end)
    if df is not None and len(df) > 0:
        return df

    raise RuntimeError(
        f"Could not download daily data for {ticker} between {start} and {end}."
    )


def _try_yfinance_daily(ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
    try:
        import yfinance as yf
        raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return None
        raw.columns = raw.columns.get_level_values(0)
        df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["open", "high", "low", "close", "volume"]
        df.index = pd.to_datetime(df.index)
        df = df.dropna()
        return df
    except Exception as exc:
        warnings.warn(f"yfinance error: {exc}", UserWarning, stacklevel=3)
        return None


def _try_massive_daily(ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
    try:
        from massive import RESTClient
        api_key = os.getenv("MASSIVE_TOKEN")
        client = RESTClient(api_key=api_key) if api_key else RESTClient()
        rows = list(client.list_aggs(ticker, 1, "day", start, end, limit=50000))
        if not rows:
            return None
        records = [
            {
                "open": r.open,
                "high": r.high,
                "low": r.low,
                "close": r.close,
                "volume": r.volume,
                "timestamp": r.timestamp,
            }
            for r in rows
        ]
        df = pd.DataFrame(records)
        df.index = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_localize(None)
        df = df.drop(columns=["timestamp"]).sort_index().dropna()
        return df
    except Exception as exc:
        warnings.warn(f"Massive API error: {exc}", UserWarning, stacklevel=3)
        return None


# ---------------------------------------------------------------------------
# Intraday bars
# ---------------------------------------------------------------------------

def load_spy_intraday(
    start: str,
    end: str,
    freq: str = "5min",
    ticker: str = "SPY",
) -> pd.DataFrame:
    """Download intraday OHLCV bars for *ticker*.

    Uses the Massive API with multiplier/timespan matching *freq*
    ('1min', '5min', '15min', '30min', '1h').  Falls back to yfinance.

    Parameters
    ----------
    start, end : 'YYYY-MM-DD' strings
    freq       : bar frequency string
    ticker     : equity symbol

    Returns
    -------
    DataFrame with columns ['open','high','low','close','volume'] and
    DatetimeIndex.
    """
    multiplier, timespan = _parse_freq(freq)

    df = _try_massive_intraday(ticker, start, end, multiplier, timespan)
    if df is not None and len(df) > 0:
        return df

    warnings.warn("Massive intraday failed; trying yfinance.", UserWarning, stacklevel=2)
    df = _try_yfinance_intraday(ticker, start, end, freq)
    if df is not None and len(df) > 0:
        return df

    raise RuntimeError(
        f"Could not download intraday data for {ticker} ({freq}) between {start} and {end}."
    )


def _parse_freq(freq: str):
    mapping = {
        "1min": (1, "minute"),
        "5min": (5, "minute"),
        "15min": (15, "minute"),
        "30min": (30, "minute"),
        "1h": (1, "hour"),
        "1hour": (1, "hour"),
    }
    if freq in mapping:
        return mapping[freq]
    raise ValueError(f"Unsupported frequency: {freq!r}")


def _try_massive_intraday(
    ticker: str, start: str, end: str, multiplier: int, timespan: str
) -> Optional[pd.DataFrame]:
    try:
        from massive import RESTClient
        api_key = os.getenv("MASSIVE_TOKEN")
        client = RESTClient(api_key=api_key) if api_key else RESTClient()
        rows = list(client.list_aggs(ticker, multiplier, timespan, start, end, limit=50000))
        if not rows:
            return None
        records = [
            {
                "open": r.open, "high": r.high,
                "low": r.low, "close": r.close,
                "volume": r.volume, "timestamp": r.timestamp,
            }
            for r in rows
        ]
        df = pd.DataFrame(records)
        df.index = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_localize(None)
        df = df.drop(columns=["timestamp"]).sort_index().dropna()
        return df
    except Exception as exc:
        warnings.warn(f"Massive intraday error: {exc}", UserWarning, stacklevel=3)
        return None


def _try_yfinance_intraday(
    ticker: str, start: str, end: str, freq: str
) -> Optional[pd.DataFrame]:
    try:
        import yfinance as yf
        interval_map = {"1min": "1m", "5min": "5m", "15min": "15m", "30min": "30m", "1h": "1h"}
        interval = interval_map.get(freq, "5m")
        raw = yf.download(
            ticker, start=start, end=end, interval=interval,
            auto_adjust=True, progress=False,
        )
        if raw is None or raw.empty:
            return None
        raw.columns = raw.columns.get_level_values(0)
        df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["open", "high", "low", "close", "volume"]
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df.dropna()
    except Exception as exc:
        warnings.warn(f"yfinance intraday error: {exc}", UserWarning, stacklevel=3)
        return None


# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------

def compute_garman_klass_variance(df: pd.DataFrame) -> pd.Series:
    """Garman-Klass realised variance estimator.

    GK_t = 0.5 * (log(H_t/L_t))^2 - (2*log(2) - 1) * (log(C_t/O_t))^2

    Parameters
    ----------
    df : DataFrame with columns 'high', 'low', 'close', 'open'

    Returns
    -------
    pd.Series indexed like df, values >= 0
    """
    log_hl = np.log(df["high"] / df["low"])
    log_co = np.log(df["close"] / df["open"])
    gk = 0.5 * log_hl**2 - (2.0 * np.log(2.0) - 1.0) * log_co**2
    return gk.clip(lower=0.0)


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute log-returns: r_t = log(P_t / P_{t-1}).

    Parameters
    ----------
    prices : price series of length N

    Returns
    -------
    pd.Series of length N-1
    """
    return np.log(prices).diff().iloc[1:]
