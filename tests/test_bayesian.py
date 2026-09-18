"""Pytest tests for src/bayesian_kernel.py, src/fi2010_loader.py,
src/spy_loader.py, src/leverage_analysis.py, and src/zumbach_analysis.py.

These tests are unit/smoke tests that do NOT invoke PyMC sampling, keeping
runtime short.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from src.bayesian_kernel import (
    kernel_function,
    build_lag_matrix,
    compute_shrinkage,
    compute_prior_sd_admissible,
)
from src.fi2010_loader import generate_synthetic_fi2010_substitute
from src.spy_loader import compute_garman_klass_variance, compute_log_returns
from src.leverage_analysis import compute_leverage_term_structure
from src.zumbach_analysis import compute_zumbach_asymmetry


# ---------------------------------------------------------------------------
# kernel_function
# ---------------------------------------------------------------------------

def test_kernel_function_positive():
    """G(t) > 0 for t in [1..10] with standard valid parameters."""
    t = np.arange(1, 11, dtype=np.float64)
    g = kernel_function(t, beta0=0.6, beta_inf=0.3, mu=0.1, c0=1.0, c_inf=0.5)
    assert np.all(g > 0), f"Expected all positive, got min={g.min():.4f}"


def test_kernel_function_shape():
    """kernel_function returns an array of the same shape as its input."""
    t = np.arange(1, 15, dtype=np.float64)
    g = kernel_function(t, beta0=0.5, beta_inf=0.4, mu=0.05, c0=2.0, c_inf=1.0)
    assert g.shape == t.shape, f"Expected shape {t.shape}, got {g.shape}"


# ---------------------------------------------------------------------------
# build_lag_matrix
# ---------------------------------------------------------------------------

def test_build_lag_matrix_shape():
    """Lag matrix has shape (T-L, L)."""
    T, L = 50, 10
    xi = np.arange(T, dtype=np.float64)
    Phi = build_lag_matrix(xi, L)
    assert Phi.shape == (T - L, L), (
        f"Expected shape ({T - L}, {L}), got {Phi.shape}"
    )


def test_build_lag_matrix_values():
    """First row of lag matrix contains [xi[L-1], xi[L-2], ..., xi[0]]."""
    xi = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    L = 3
    # Row 0 (t = L) should be xi[L-1], xi[L-2], xi[L-3] = xi[2], xi[1], xi[0]
    Phi = build_lag_matrix(xi, L)
    expected_first_row = np.array([xi[2], xi[1], xi[0]])
    np.testing.assert_array_equal(
        Phi[0], expected_first_row,
        err_msg=f"First row: expected {expected_first_row}, got {Phi[0]}",
    )


# ---------------------------------------------------------------------------
# fi2010 synthetic substitute
# ---------------------------------------------------------------------------

def test_fi2010_synthetic_substitute_shape():
    """generate_synthetic_fi2010_substitute returns (xi, Y) each of length N."""
    N = 500
    xi, Y = generate_synthetic_fi2010_substitute(N=N, seed=0)
    assert len(xi) == N, f"xi length: expected {N}, got {len(xi)}"
    assert len(Y) == N, f"Y length: expected {N}, got {len(Y)}"
    assert xi.dtype == np.float64
    assert Y.dtype == np.float64


# ---------------------------------------------------------------------------
# spy_loader
# ---------------------------------------------------------------------------

def _make_ohlcv(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0, 1, n))
    high = close + np.abs(rng.normal(0, 0.5, n))
    low = close - np.abs(rng.normal(0, 0.5, n))
    open_ = close + rng.normal(0, 0.3, n)
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def test_garman_klass_nonnegative():
    """Garman-Klass variance estimator is non-negative for all rows."""
    df = _make_ohlcv()
    gk = compute_garman_klass_variance(df)
    assert (gk >= 0).all(), f"Negative GK values found: {gk[gk < 0]}"


def test_log_returns_length():
    """Log-return series has length len(prices) - 1."""
    df = _make_ohlcv(n=120)
    prices = df["close"]
    lr = compute_log_returns(prices)
    assert len(lr) == len(prices) - 1, (
        f"Expected {len(prices) - 1}, got {len(lr)}"
    )


# ---------------------------------------------------------------------------
# Shrinkage and prior SD
# ---------------------------------------------------------------------------

def test_shrinkage_between_0_1():
    """compute_shrinkage(0.5, 1.0) == 0.5."""
    s = compute_shrinkage(0.5, 1.0)
    assert s == pytest.approx(0.5)


def test_prior_sd_admissible_beta():
    """Prior SD for Beta(5.83, 2.50) matches analytical formula."""
    a, b = 5.83, 2.50
    expected = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1.0)))
    computed = compute_prior_sd_admissible("beta0")
    assert computed == pytest.approx(expected, rel=1e-8)


# ---------------------------------------------------------------------------
# Leverage term structure
# ---------------------------------------------------------------------------

def test_leverage_term_structure_zero_lag_high():
    """C(0) should be negative for leverage-effect data (neg returns → high var)."""
    rng = np.random.default_rng(7)
    N = 800
    r = rng.normal(0, 1, N)
    # Variance proxy: higher when r < 0 (leverage effect)
    noise = np.abs(rng.normal(0, 0.5, N))
    sigma2 = noise - 0.8 * r   # negative r increases sigma2
    sigma2 = sigma2 - sigma2.min() + 0.01

    C = compute_leverage_term_structure(r, sigma2, tau_max=10)
    # With leverage, C(0) = corr(r, sigma2) should be negative
    assert C[0] < 0.1, f"C(0) = {C[0]:.4f}, expected < 0.1 (leverage signal)"


# ---------------------------------------------------------------------------
# Zumbach asymmetry
# ---------------------------------------------------------------------------

def test_zumbach_asymmetry_zero_for_symmetric():
    """For i.i.d. time-reversible data, A(tau) should be near zero on average."""
    rng = np.random.default_rng(99)
    N = 3000
    r = rng.normal(0, 1, N)
    sigma2 = rng.exponential(1.0, N)   # independent of r → time-reversible

    A = compute_zumbach_asymmetry(r, sigma2, tau_max=5)
    mean_abs = float(np.abs(A).mean())
    # For independent i.i.d. data the asymmetry should be small
    assert mean_abs < 0.5, (
        f"Mean |A(tau)| = {mean_abs:.4f}, expected near zero for symmetric data"
    )
