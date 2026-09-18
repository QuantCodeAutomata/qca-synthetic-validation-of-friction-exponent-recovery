"""
Quartic-potential stationary distribution analysis.

Quartic potential:  U(y) = a*y^2/2 + c3*y^3/6 + d*y^4/4

The stationary density of the overdamped Langevin equation
    dY = -U'(Y) dt + sigma dW
is  p(y) ∝ exp(-2*U(y)/sigma^2).

The log-price V = exp(Y) is used as a stylised volatility proxy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats
from scipy.stats import skew as scipy_skew


# ---------------------------------------------------------------------------
# Potential
# ---------------------------------------------------------------------------


def quartic_potential(y: float | np.ndarray, a: float, c3: float, d: float) -> float | np.ndarray:
    """Quartic potential U(y) = a*y^2/2 + c3*y^3/6 + d*y^4/4.

    Parameters
    ----------
    y : float or ndarray
    a, c3, d : float
        Potential coefficients.

    Returns
    -------
    float or ndarray
        U(y).
    """
    return a * y ** 2 / 2.0 + c3 * y ** 3 / 6.0 + d * y ** 4 / 4.0


# ---------------------------------------------------------------------------
# Stationary density
# ---------------------------------------------------------------------------

_QUAD_DOMAIN = (-20.0, 20.0)


def stationary_density(
    y_grid: np.ndarray,
    a: float,
    c3: float,
    d: float,
    sigma: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Compute the stationary density p(y) = Z^{-1} * exp(-2*U(y)/sigma^2).

    The partition function Z is computed by numerical integration on
    [-20, 20] via :func:`scipy.integrate.quad`.

    Parameters
    ----------
    y_grid : ndarray
        Grid of y-values at which to evaluate p.
    a, c3, d : float
        Potential coefficients.
    sigma : float
        Noise amplitude.

    Returns
    -------
    Z : float
        Partition function.
    p_values : ndarray
        Density evaluated on *y_grid*.
    """
    def unnorm(y: float) -> float:
        return float(np.exp(-2.0 * quartic_potential(y, a, c3, d) / sigma ** 2))

    Z, _ = integrate.quad(unnorm, *_QUAD_DOMAIN, limit=200)
    p_values = np.exp(-2.0 * quartic_potential(y_grid, a, c3, d) / sigma ** 2) / Z
    return Z, p_values


# ---------------------------------------------------------------------------
# Stationary moments of V = exp(Y)
# ---------------------------------------------------------------------------


def stationary_moments_V(
    a: float,
    c3: float,
    d: float,
    sigma: float = 1.0,
    n_moments: int = 4,
) -> dict:
    """Compute moments of V = exp(Y) under the stationary distribution.

    E[V^k] = integral exp(k*y) * p(y) dy  for k = 1, ..., n_moments.

    Returns mean, variance, and skewness of V.

    Parameters
    ----------
    a, c3, d : float
        Potential coefficients.
    sigma : float
        Noise amplitude.
    n_moments : int
        Number of raw moments to compute.

    Returns
    -------
    dict with keys
        'mean_V', 'var_V', 'skew_V', 'EV1', 'EV2', 'EV3'
    """
    Z, _ = stationary_density(np.array([0.0]), a, c3, d, sigma)

    def integrand_k(y: float, k: float) -> float:
        return float(np.exp(k * y - 2.0 * quartic_potential(y, a, c3, d) / sigma ** 2))

    raw = {}
    for k in range(1, max(n_moments, 3) + 1):
        val, _ = integrate.quad(integrand_k, *_QUAD_DOMAIN, args=(float(k),), limit=200)
        raw[k] = val / Z

    EV1 = raw[1]
    EV2 = raw[2]
    EV3 = raw[3]

    mean_V = EV1
    var_V = EV2 - EV1 ** 2
    # Skewness: (E[V^3] - 3*E[V]*Var - E[V]^3) / Var^{3/2}
    skew_V = (EV3 - 3.0 * EV1 * var_V - EV1 ** 3) / var_V ** 1.5 if var_V > 0 else np.nan

    return {
        "mean_V": mean_V,
        "var_V": var_V,
        "skew_V": skew_V,
        "EV1": EV1,
        "EV2": EV2,
        "EV3": EV3,
    }


# ---------------------------------------------------------------------------
# MLE fitting
# ---------------------------------------------------------------------------


def fit_quartic_potential_mle(
    data: np.ndarray,
) -> tuple[float, float, float, float]:
    """MLE fitting of the quartic potential to data.

    Minimises the negative log-likelihood
        -sum_i log p(y_i; a, c3, d)
    subject to d > 0 using L-BFGS-B.

    Parameters
    ----------
    data : ndarray, shape (n,)
        Observed values assumed to be drawn from the stationary distribution.

    Returns
    -------
    a_hat, c3_hat, d_hat : float
        Fitted parameters.
    nll : float
        Negative log-likelihood at the optimum.
    """
    def neg_log_lik(params: np.ndarray) -> float:
        a, c3, d = params
        if d <= 0:
            return 1e12
        Z, _ = stationary_density(data, a, c3, d)
        if Z <= 0:
            return 1e12
        nll = -np.sum(-2.0 * quartic_potential(data, a, c3, d) / 1.0 - np.log(Z))
        return float(nll)

    x0 = np.array([1.0, 0.0, 1.0])
    bounds = [(None, None), (None, None), (1e-6, None)]
    result = optimize.minimize(
        neg_log_lik,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    a_hat, c3_hat, d_hat = result.x
    return float(a_hat), float(c3_hat), float(d_hat), float(result.fun)


# ---------------------------------------------------------------------------
# Bistability check
# ---------------------------------------------------------------------------


def check_bistability(a: float, c3: float, d: float) -> dict:
    """Check whether the quartic potential U has two local minima.

    A necessary condition for bistability is c3^2 > 16*a*d
    (discriminant condition on U''(y) = 0 having two distinct real roots).

    Also returns the critical points of U' = 0:
        a*y + c3*y^2/2 + d*y^3 = 0
    i.e., y*(d*y^2 + c3*y/2 + a) = 0.

    Parameters
    ----------
    a, c3, d : float
        Potential coefficients.

    Returns
    -------
    dict with keys
        'is_bistable', 'crit_sq_excess', 'critical_points'
    """
    crit_sq_excess = c3 ** 2 - 16.0 * a * d
    is_bistable = bool(crit_sq_excess > 0)

    # Roots of U'(y) = d*y^3 + c3*y^2/2 + a*y = y*(d*y^2 + c3/2*y + a)
    discriminant = (c3 / 2.0) ** 2 - 4.0 * d * a
    crit_points = [0.0]
    if discriminant >= 0 and d != 0:
        sqrt_disc = np.sqrt(discriminant)
        crit_points.append((-c3 / 2.0 + sqrt_disc) / (2.0 * d))
        crit_points.append((-c3 / 2.0 - sqrt_disc) / (2.0 * d))

    return {
        "is_bistable": is_bistable,
        "crit_sq_excess": float(crit_sq_excess),
        "critical_points": sorted(set(round(x, 10) for x in crit_points)),
    }


# ---------------------------------------------------------------------------
# Moment sweep table
# ---------------------------------------------------------------------------


def moment_sweep_table(
    a: float = 1.0,
    d: float = 1.0,
    sigma: float = 1.0,
    c3_values: list[float] | None = None,
) -> pd.DataFrame:
    """Compute stationary moments of V = exp(Y) for a range of c3 values.

    Parameters
    ----------
    a : float
        Quadratic coefficient (default 1.0).
    d : float
        Quartic coefficient (default 1.0).
    sigma : float
        Noise amplitude (default 1.0).
    c3_values : list of float or None
        Values of the cubic coefficient to sweep.
        Default: [0, -0.5, -1.0, -1.5, -2.0].

    Returns
    -------
    pd.DataFrame
        Rows indexed by c3, columns: c3, mean_V, var_V, skew_V, EV1, EV2, EV3.
    """
    if c3_values is None:
        c3_values = [0.0, -0.5, -1.0, -1.5, -2.0]

    rows = []
    for c3 in c3_values:
        moments = stationary_moments_V(a, c3, d, sigma=sigma)
        moments["c3"] = c3
        rows.append(moments)

    df = pd.DataFrame(rows)[["c3", "mean_V", "var_V", "skew_V", "EV1", "EV2", "EV3"]]
    return df


# ---------------------------------------------------------------------------
# Sample skewness utility
# ---------------------------------------------------------------------------


def compute_sample_skewness(data: np.ndarray) -> tuple[float, float]:
    """Compute sample skewness and its standard error sqrt(6/N).

    Parameters
    ----------
    data : 1-D array

    Returns
    -------
    (skewness, se) : tuple of floats
    """
    data = np.asarray(data, dtype=np.float64)
    N = len(data)
    skewness = float(stats.skew(data, bias=False))
    se = float(np.sqrt(6.0 / N))
    return skewness, se
