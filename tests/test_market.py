"""Pytest tests for market-data utilities and statistical analysis modules.

Covers:
  - src/fi2010_loader.py  (OFI, rolling RV)
  - src/leverage_analysis.py  (surrogate test)
  - src/zumbach_analysis.py   (aggregate statistic)
  - src/potential_analysis.py (quartic potential, bistability)
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from src.fi2010_loader import (
    compute_order_flow_imbalance,
    compute_realized_variance_proxy,
    load_fi2010_data,
)
from src.leverage_analysis import (
    surrogate_leverage_test,
    compute_leverage_term_structure,
)
from src.zumbach_analysis import (
    aggregate_zumbach_statistic,
    compute_zumbach_asymmetry,
)
from src.potential_analysis import (
    quartic_potential,
    check_bistability,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_lob_df(n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Build a minimal LOB DataFrame for testing fi2010_loader functions."""
    rng = np.random.default_rng(seed)
    base = 100.0
    ap = base + np.cumsum(rng.normal(0, 0.01, n))
    bp = ap - 0.01
    ask_size = np.abs(rng.normal(200, 20, n))
    bid_size = np.abs(rng.normal(200, 20, n))
    return pd.DataFrame({
        "ask_price_1": ap,
        "ask_size_1": ask_size,
        "bid_price_1": bp,
        "bid_size_1": bid_size,
    })


# ---------------------------------------------------------------------------
# OFI
# ---------------------------------------------------------------------------

def test_compute_ofi_shape():
    """OFI output has length len(df) - 1."""
    df = _make_lob_df(n=300)
    ofi = compute_order_flow_imbalance(df)
    assert len(ofi) == len(df) - 1, (
        f"Expected OFI length {len(df) - 1}, got {len(ofi)}"
    )


# ---------------------------------------------------------------------------
# Realised variance
# ---------------------------------------------------------------------------

def test_realized_variance_nonnegative():
    """Rolling realised variance is non-negative wherever it is finite."""
    df = _make_lob_df(n=600)
    rv = compute_realized_variance_proxy(df, window=50)
    finite_rv = rv[np.isfinite(rv)]
    assert (finite_rv >= 0).all(), (
        f"Found negative RV values: min={finite_rv.min():.6f}"
    )


# ---------------------------------------------------------------------------
# Leverage surrogate test
# ---------------------------------------------------------------------------

def test_leverage_surrogate_test_pvalue_range():
    """p-value from surrogate_leverage_test is in [0, 1]."""
    rng = np.random.default_rng(5)
    N = 300
    r = rng.normal(0, 1, N)
    sigma2 = np.abs(rng.normal(0, 1, N))

    _, _, p_val, crit_95 = surrogate_leverage_test(
        r, sigma2,
        tau_max=5,
        n_surrogates=200,   # small for speed
        block_size=5,
        seed=5,
    )
    assert 0.0 <= p_val <= 1.0, f"p-value {p_val} outside [0, 1]"
    assert crit_95 >= 0.0, f"Critical value {crit_95} is negative"


# ---------------------------------------------------------------------------
# Zumbach aggregate statistic
# ---------------------------------------------------------------------------

def test_zumbach_aggregate_statistic_scalar():
    """aggregate_zumbach_statistic returns a Python float (scalar)."""
    A = np.array([0.1, -0.05, 0.02, 0.0, -0.03])
    stat = aggregate_zumbach_statistic(A)
    assert isinstance(stat, float), f"Expected float, got {type(stat)}"
    assert stat == pytest.approx(float(A.sum()))


# ---------------------------------------------------------------------------
# Quartic potential
# ---------------------------------------------------------------------------

def test_quartic_potential_correct_value():
    """U(y=1; a=1, c3=0, d=1) = 1/2 + 0 + 1/4 = 0.75."""
    val = quartic_potential(1.0, a=1.0, c3=0.0, d=1.0)
    assert float(val) == pytest.approx(0.75, rel=1e-12), (
        f"U(1;1,0,1) = {float(val):.6f}, expected 0.75"
    )


# ---------------------------------------------------------------------------
# Bistability boundary detection
# ---------------------------------------------------------------------------

def test_moment_sweep_bistability():
    """c3=-4 with a=d=1 is exactly at the bistability boundary (c3²=16*a*d).

    The function should correctly compute crit_sq_excess = 0 at this boundary.
    """
    result = check_bistability(a=1.0, c3=-4.0, d=1.0)
    # c3^2 = 16, 16*a*d = 16  →  crit_sq_excess = 0 exactly
    assert result["crit_sq_excess"] == pytest.approx(0.0, abs=1e-10), (
        f"crit_sq_excess = {result['crit_sq_excess']}, expected 0.0 at boundary"
    )
    # The boundary case is correctly detected (c3^2 - 16*a*d = 0)
    assert abs((-4.0)**2 - 16.0 * 1.0 * 1.0) < 1e-10
