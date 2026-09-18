"""Loader and feature-engineering utilities for the FI-2010 limit-order-book dataset.

The FI-2010 ZScore_CF format stores 144 columns:
  - Columns 0-39 : 10 price/volume levels (ask_price_i, ask_size_i, bid_price_i, bid_size_i)
  - Columns 40-148: derived features and mid-price columns
  - Last 5 columns : horizon labels (-1 prediction horizon not used here)

If the raw file is absent a synthetic substitute is generated for testing.
"""

from typing import Tuple
import os
import warnings
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Column layout constants for ZScore_CF format
# ---------------------------------------------------------------------------

_LEVEL_COLS = 10          # 10 price levels
_FEATURES_PER_LEVEL = 4   # ask_price, ask_size, bid_price, bid_size

# Indices into a single row for level 1 (0-based)
_ASK_PRICE_1 = 0
_ASK_SIZE_1  = 1
_BID_PRICE_1 = 2
_BID_SIZE_1  = 3


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_fi2010_data(filepath: str, max_records: int = 15000) -> pd.DataFrame:
    """Load FI-2010 limit-order-book data from a ZScore_CF text file.

    Columns returned: ask_price_1, ask_size_1, bid_price_1, bid_size_1
    (level-1 only, sufficient for OFI and mid-price computations).

    If *filepath* does not exist, a synthetic substitute is returned and a
    warning is emitted.

    Parameters
    ----------
    filepath    : path to Train_Dst_NoAuction_ZScore_CF_1.txt (or similar)
    max_records : maximum number of rows to load

    Returns
    -------
    pd.DataFrame with columns ['ask_price_1','ask_size_1','bid_price_1','bid_size_1']
    """
    if not os.path.exists(filepath):
        warnings.warn(
            f"FI-2010 file not found: {filepath!r}. "
            "Using synthetic substitute – results are for testing only.",
            UserWarning,
            stacklevel=2,
        )
        xi, Y = generate_synthetic_fi2010_substitute(N=max_records)
        # Build a minimal DataFrame that downstream functions expect
        rng = np.random.default_rng(0)
        base_price = 100.0
        ap = base_price + np.cumsum(rng.normal(0, 0.01, max_records))
        bp = ap - 0.01
        return pd.DataFrame({
            "ask_price_1": ap,
            "ask_size_1":  np.abs(xi) * 1000 + 100,
            "bid_price_1": bp,
            "bid_size_1":  np.abs(Y) * 1000 + 100,
        })

    raw = np.loadtxt(filepath, max_rows=max_records)
    n = min(len(raw), max_records)
    raw = raw[:n]
    return pd.DataFrame({
        "ask_price_1": raw[:, _ASK_PRICE_1],
        "ask_size_1":  raw[:, _ASK_SIZE_1],
        "bid_price_1": raw[:, _BID_PRICE_1],
        "bid_size_1":  raw[:, _BID_SIZE_1],
    })


def compute_order_flow_imbalance(df: pd.DataFrame) -> np.ndarray:
    """Compute level-1 order-flow imbalance (OFI) series.

    OFI_t = delta_bid_vol_1 - delta_ask_vol_1
    where delta = current - previous value (first-difference).
    The output is normalised to zero mean / unit variance.

    Parameters
    ----------
    df : DataFrame with columns bid_size_1, ask_size_1

    Returns
    -------
    ofi : ndarray of length len(df) - 1
    """
    delta_bid = df["bid_size_1"].diff().dropna().values
    delta_ask = df["ask_size_1"].diff().dropna().values
    ofi = delta_bid - delta_ask
    std = ofi.std()
    if std > 0:
        ofi = ofi / std
    return ofi


def compute_realized_variance_proxy(
    df: pd.DataFrame,
    window: int = 200,
) -> np.ndarray:
    """Rolling realised variance of mid-price log-returns.

    Mid-price = (ask_price_1 + bid_price_1) / 2.
    Log-return r_t = log(mid_t / mid_{t-1}).
    Rolling variance over the last *window* events.

    Parameters
    ----------
    df     : DataFrame with ask_price_1, bid_price_1
    window : rolling window length in events

    Returns
    -------
    rv : ndarray of length len(df) - 1  (NaN for the first window-1 entries)
    """
    mid = (df["ask_price_1"] + df["bid_price_1"]) / 2.0
    log_ret = np.log(mid).diff()           # length N, first element NaN
    log_ret_s = log_ret.iloc[1:]           # length N-1, all finite
    rv = log_ret_s.rolling(window, min_periods=window).var().values
    return rv.astype(np.float64)


def prepare_fi2010_model_inputs(
    filepath: str,
    N: int = 15000,
    window: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load FI-2010 data and return aligned (xi, Y) arrays.

    xi is the OFI series; Y is the rolling realised variance.
    Both are trimmed to the same valid (non-NaN) length, at most N.

    Parameters
    ----------
    filepath : path to ZScore_CF text file
    N        : maximum records to use
    window   : rolling window for realised variance

    Returns
    -------
    (xi, Y) : two ndarrays of equal length
    """
    df = load_fi2010_data(filepath, max_records=N)
    xi = compute_order_flow_imbalance(df)          # length N-1
    rv = compute_realized_variance_proxy(df, window=window)  # length N-1

    # Align: both start at the same index; rv has NaN for first window-1
    valid = np.isfinite(xi) & np.isfinite(rv)
    xi = xi[valid]
    rv = rv[valid]
    maxlen = min(len(xi), N)
    return xi[:maxlen], rv[:maxlen]


def generate_synthetic_fi2010_substitute(
    N: int = 15000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic (xi, Y) with a known kernel for unit-testing.

    xi_t is white noise; Y_t is a convolution of xi with a power-law kernel
    plus Gaussian noise.

    Parameters
    ----------
    N    : number of time steps
    seed : random seed

    Returns
    -------
    (xi, Y) : ndarrays of length N
    """
    rng = np.random.default_rng(seed)
    xi = rng.normal(0.0, 1.0, N)

    # Known kernel: G(t) = t^(-0.3) * exp(-0.05*t) with L=100 lags
    L = 100
    t_arr = np.arange(1, L + 1, dtype=np.float64)
    g = np.power(t_arr, -0.3) * np.exp(-0.05 * t_arr)
    g /= g.sum()  # normalise

    # Convolution
    Y_signal = np.convolve(xi, g, mode="full")[:N]
    noise = rng.normal(0.0, 0.1, N)
    Y = Y_signal + noise
    return xi, Y
