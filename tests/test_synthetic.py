"""
Pytest suite for the synthetic experiments.

All tests use real code paths with fixed seeds for reproducibility.
No mocking is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

from src.fdt_analysis import estimate_fdt_ratio, generate_athermal_trajectory
from src.gle_simulation import (
    estimate_friction_exponent,
    run_mc_friction_recovery,
    simulate_gle_spectral,
)
from src.leverage_analysis import (
    compute_leverage_term_structure,
    simulate_leverage_model,
)
from src.potential_analysis import (
    check_bistability,
    moment_sweep_table,
    quartic_potential,
    stationary_density,
)
from src.zumbach_analysis import compute_zumbach_asymmetry


# ---------------------------------------------------------------------------
# GLE simulation
# ---------------------------------------------------------------------------


def test_gle_simulation_shape():
    """Output array should have exactly N elements."""
    for N in [256, 1024, 2 ** 14]:
        Y = simulate_gle_spectral(N, alpha=0.6, seed=0)
        assert Y.shape == (N,), f"Expected shape ({N},), got {Y.shape}"


def test_gle_simulation_seed_reproducibility():
    """Identical seeds must produce identical trajectories."""
    Y1 = simulate_gle_spectral(1024, alpha=0.5, seed=99)
    Y2 = simulate_gle_spectral(1024, alpha=0.5, seed=99)
    np.testing.assert_array_equal(Y1, Y2)


def test_friction_exponent_rough_estimate():
    """For alpha=0.7 and N=2^16, estimate should be within 0.2 of true."""
    alpha_true = 0.7
    Y = simulate_gle_spectral(2 ** 16, alpha=alpha_true, seed=7)
    alpha_hat = estimate_friction_exponent(Y, band_frac=(0.1, 0.5))
    assert abs(alpha_hat - alpha_true) < 0.2, (
        f"Estimate {alpha_hat:.4f} deviates more than 0.2 from true {alpha_true}"
    )


def test_mc_friction_recovery_bias_small():
    """For alpha=0.6 and N=2^18, Monte Carlo bias should be < 0.1."""
    res = run_mc_friction_recovery(
        alpha=0.6,
        N_list=[2 ** 18],
        n_mc=20,
        base_seed=42,
    )
    bias = float(np.abs(res["bias"][0]))
    assert bias < 0.1, f"Bias {bias:.4f} exceeds 0.1 for N=2^18"


# ---------------------------------------------------------------------------
# FDT analysis
# ---------------------------------------------------------------------------


def test_fdt_ratio_shape():
    """estimate_fdt_ratio must return two arrays of equal positive length."""
    N = 2 ** 13
    Y = generate_athermal_trajectory(N, alpha=0.6, seed=1)
    omega, X_hat = estimate_fdt_ratio(Y, alpha=0.6, n_bins=30)
    assert omega.ndim == 1
    assert X_hat.ndim == 1
    assert len(omega) == len(X_hat)
    assert len(omega) > 0


# ---------------------------------------------------------------------------
# Quartic potential
# ---------------------------------------------------------------------------


def test_quartic_potential_value():
    """U(0) must be 0 for any parameter values."""
    for a, c3, d in [(1.0, 0.0, 1.0), (2.0, -1.0, 0.5), (0.5, 0.3, 2.0)]:
        val = quartic_potential(0.0, a, c3, d)
        assert val == pytest.approx(0.0), f"U(0) = {val} != 0 for a={a}, c3={c3}, d={d}"


def test_stationary_density_normalization():
    """Numerically integrating p(y) over [-10, 10] should be ≈ 1."""
    y_grid = np.linspace(-10, 10, 2000)
    Z, p = stationary_density(y_grid, a=1.0, c3=0.0, d=1.0, sigma=1.0)
    integral = np.trapz(p, y_grid)
    assert integral == pytest.approx(1.0, abs=0.01), (
        f"Density integral {integral:.4f} deviates from 1.0"
    )


def test_moment_sweep_table_shape():
    """moment_sweep_table with default c3_values should return a 5-row DataFrame."""
    df = moment_sweep_table()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 5
    for col in ["c3", "mean_V", "var_V", "skew_V"]:
        assert col in df.columns, f"Missing column '{col}'"


def test_bistability_check_false():
    """For a=1, d=1, c3=0, bistability condition c3^2 > 16*a*d is False."""
    result = check_bistability(a=1.0, c3=0.0, d=1.0)
    assert result["is_bistable"] is False
    assert result["crit_sq_excess"] < 0


# ---------------------------------------------------------------------------
# Leverage model
# ---------------------------------------------------------------------------


def test_leverage_model_shape():
    """All output arrays from simulate_leverage_model must have length T."""
    T = 500
    mu_Y = float(np.log(0.04))
    out = simulate_leverage_model(
        T=T, dt=0.01, kappa=3.0, nu=1.0, eta=25.0,
        mu_Y=mu_Y, g=1.0, rho=-0.3, seed=0,
    )
    for key in ["X", "Y", "h", "sigma", "V"]:
        assert key in out, f"Missing key '{key}'"
        assert out[key].shape == (T,), f"{key}: expected ({T},), got {out[key].shape}"


# ---------------------------------------------------------------------------
# Zumbach analysis
# ---------------------------------------------------------------------------


def test_zumbach_asymmetry_shape():
    """compute_zumbach_asymmetry should return an array of length tau_max."""
    T = 1000
    returns = np.random.default_rng(0).standard_normal(T)
    variance_proxy = np.abs(returns)
    tau_max = 8
    A = compute_zumbach_asymmetry(returns, variance_proxy, tau_max=tau_max)
    assert A.shape == (tau_max,), f"Expected ({tau_max},), got {A.shape}"


# ---------------------------------------------------------------------------
# Leverage term structure
# ---------------------------------------------------------------------------


def test_leverage_term_structure_length():
    """compute_leverage_term_structure should return length tau_max + 1."""
    T = 500
    rng = np.random.default_rng(42)
    returns = rng.standard_normal(T)
    variance_proxy = np.exp(rng.standard_normal(T))
    tau_max = 15
    C = compute_leverage_term_structure(returns, variance_proxy, tau_max=tau_max)
    assert C.shape == (tau_max + 1,), f"Expected ({tau_max + 1},), got {C.shape}"
