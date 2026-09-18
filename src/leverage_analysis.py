"""
Leverage-effect analysis for stochastic volatility models.

Model (Euler-Maruyama):
    dX   = sigma * dW^X,                    sigma = exp(Y/2)
    dh   = -eta*h*dt + g*dX
    dY   = [-kappa*(Y - mu_Y) - h]*dt + nu*dW^Y

dW^X and dW^Y are correlated with coefficient rho.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate_leverage_model(
    T: int,
    dt: float,
    kappa: float,
    nu: float,
    eta: float,
    mu_Y: float,
    g: float,
    rho: float,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Euler-Maruyama simulation of the leverage SDE system.

    Parameters
    ----------
    T : int
        Number of time steps.
    dt : float
        Step size.
    kappa : float
        Mean-reversion speed for log-variance Y.
    nu : float
        Volatility of log-variance.
    eta : float
        Decay rate of the leverage term h.
    mu_Y : float
        Long-run mean of Y (log-variance).
    g : float
        Leverage coupling strength.
    rho : float
        Instantaneous correlation between dW^X and dW^Y, in [-1, 1].
    seed : int or None
        RNG seed.

    Returns
    -------
    dict with keys 'X', 'Y', 'h', 'sigma', 'V'
        Each is an ndarray of length T.
    """
    rng = np.random.default_rng(seed)
    sqrt_dt = np.sqrt(dt)
    sqrt_one_minus_rho2 = np.sqrt(max(1.0 - rho ** 2, 0.0))

    X = np.zeros(T)
    Y = np.zeros(T)
    h = np.zeros(T)

    Y[0] = mu_Y

    for t in range(T - 1):
        sigma_t = np.exp(Y[t] / 2.0)

        Z1 = rng.standard_normal()
        Z2 = rng.standard_normal()
        dW_X = sqrt_dt * Z1
        dW_Y = sqrt_dt * (rho * Z1 + sqrt_one_minus_rho2 * Z2)

        dX = sigma_t * dW_X
        dh = -eta * h[t] * dt + g * dX
        dY = (-kappa * (Y[t] - mu_Y) - h[t]) * dt + nu * dW_Y

        X[t + 1] = X[t] + dX
        h[t + 1] = h[t] + dh
        Y[t + 1] = Y[t] + dY

    sigma_arr = np.exp(Y / 2.0)
    V = np.exp(Y)

    return {"X": X, "Y": Y, "h": h, "sigma": sigma_arr, "V": V}


# ---------------------------------------------------------------------------
# Stationary-moment computation
# ---------------------------------------------------------------------------


def compute_stationary_moments_leverage(
    T: int,
    dt: float,
    kappa: float,
    nu: float,
    eta: float,
    mu_Y: float,
    g: float,
    rho: float,
    burn_frac: float = 0.3,
    n_seeds: int = 5,
    seed: int = 42,
) -> tuple[float, float]:
    """Estimate stationary mean and std of V = exp(Y) averaged over seeds.

    Parameters
    ----------
    T : int
        Number of time steps per seed.
    dt : float
        Step size.
    kappa, nu, eta, mu_Y, g, rho : float
        Model parameters.
    burn_frac : float
        Fraction of trajectory discarded as burn-in.
    n_seeds : int
        Number of independent realisations to average.
    seed : int
        Base seed; seed k uses ``seed + k``.

    Returns
    -------
    mean_V : float
    std_V : float
    """
    burn = int(T * burn_frac)
    all_V = []
    for k in range(n_seeds):
        out = simulate_leverage_model(T, dt, kappa, nu, eta, mu_Y, g, rho, seed=seed + k)
        all_V.append(out["V"][burn:])
    V_cat = np.concatenate(all_V)
    return float(V_cat.mean()), float(V_cat.std(ddof=1))


# ---------------------------------------------------------------------------
# Parameter sweep
# ---------------------------------------------------------------------------


def run_leverage_sweep(
    g_values: list[float],
    rho_values: list[float],
    T: int = 100_000,
    dt: float = 0.01,
    kappa: float = 3.0,
    nu: float = 1.0,
    eta: float = 25.0,
    mu_Y: float | None = None,
    n_seeds: int = 3,
) -> pd.DataFrame:
    """Sweep (g, rho) parameter space and report stationary moments of V.

    Parameters
    ----------
    g_values : list of float
        Leverage coupling strengths.
    rho_values : list of float
        Instantaneous correlations.
    T : int
        Steps per simulation.
    dt : float
        Step size.
    kappa, nu, eta : float
        Model parameters.
    mu_Y : float or None
        log-variance mean; defaults to log(0.04).
    n_seeds : int
        Number of seeds to average.

    Returns
    -------
    pd.DataFrame
        Columns: 'g', 'rho', 'mean_V', 'std_V', 'pct_change_mean', 'pct_change_std'.
    """
    if mu_Y is None:
        mu_Y = float(np.log(0.04))

    rows = []
    for g in g_values:
        for rho in rho_values:
            mean_V, std_V = compute_stationary_moments_leverage(
                T, dt, kappa, nu, eta, mu_Y, g, rho, n_seeds=n_seeds
            )
            rows.append({"g": g, "rho": rho, "mean_V": mean_V, "std_V": std_V})

    df = pd.DataFrame(rows)

    # Baseline: g=0, rho=0
    baseline = df.loc[(df["g"] == 0) & (df["rho"] == 0)]
    if len(baseline) == 0:
        base_mean, base_std = df.iloc[0]["mean_V"], df.iloc[0]["std_V"]
    else:
        base_mean = float(baseline["mean_V"].iloc[0])
        base_std = float(baseline["std_V"].iloc[0])

    df["pct_change_mean"] = 100.0 * (df["mean_V"] - base_mean) / base_mean
    df["pct_change_std"] = 100.0 * (df["std_V"] - base_std) / base_std
    return df


# ---------------------------------------------------------------------------
# Leverage term structure
# ---------------------------------------------------------------------------


def compute_leverage_term_structure(
    returns: np.ndarray,
    variance_proxy: np.ndarray,
    tau_max: int = 20,
) -> np.ndarray:
    """Compute C(tau) = corr(r_t, sigma^2_{t+tau}) for tau = 0, ..., tau_max.

    Parameters
    ----------
    returns : ndarray, shape (T,)
        Return series r_t.
    variance_proxy : ndarray, shape (T,)
        Variance proxy sigma^2_t (e.g., V = exp(Y)).
    tau_max : int
        Maximum lag.

    Returns
    -------
    ndarray, shape (tau_max + 1,)
        C(tau) for tau = 0, ..., tau_max.
    """
    T = len(returns)
    r = returns - returns.mean()
    v = variance_proxy - variance_proxy.mean()
    std_r = returns.std()
    std_v = variance_proxy.std()
    denom = std_r * std_v if std_r > 0 and std_v > 0 else 1.0

    C = np.zeros(tau_max + 1)
    for tau in range(tau_max + 1):
        n = T - tau
        C[tau] = np.dot(r[:n], v[tau : tau + n]) / (n * denom)
    return C


def leverage_term_structure_statistic(C: np.ndarray) -> float:
    """L = sum_{tau>0} |C(tau)| / |C(0)|.

    Parameters
    ----------
    C : ndarray, shape (tau_max + 1,)
        Term structure from :func:`compute_leverage_term_structure`.

    Returns
    -------
    float
        Leverage statistic L.
    """
    if C[0] == 0.0:
        return 0.0
    return float(np.sum(np.abs(C[1:])) / np.abs(C[0]))


# ---------------------------------------------------------------------------
# Surrogate test
# ---------------------------------------------------------------------------


def surrogate_leverage_test(
    returns: np.ndarray,
    variance_proxy: np.ndarray,
    tau_max: int = 20,
    n_surrogates: int = 2000,
    block_size: int = 10,
    seed: int = 42,
) -> tuple[float, np.ndarray, float, float]:
    """Block sign-resampling surrogate test for the leverage term structure.

    Surrogates are constructed by randomly flipping the signs of *returns*
    in contiguous blocks of length *block_size*, destroying the lagged
    leverage correlation while preserving contemporaneous structure.

    Parameters
    ----------
    returns : ndarray, shape (T,)
    variance_proxy : ndarray, shape (T,)
    tau_max : int
    n_surrogates : int
    block_size : int
        Length of each flipped block.
    seed : int

    Returns
    -------
    observed_L : float
    surrogate_L : ndarray, shape (n_surrogates,)
    p_value : float
    critical_value_95 : float
    """
    rng = np.random.default_rng(seed)
    T = len(returns)

    C_obs = compute_leverage_term_structure(returns, variance_proxy, tau_max)
    observed_L = leverage_term_structure_statistic(C_obs)

    n_blocks = int(np.ceil(T / block_size))
    surrogate_L = np.zeros(n_surrogates)

    for s in range(n_surrogates):
        signs = np.repeat(rng.choice([-1.0, 1.0], size=n_blocks), block_size)[:T]
        r_surr = returns * signs
        C_s = compute_leverage_term_structure(r_surr, variance_proxy, tau_max)
        surrogate_L[s] = leverage_term_structure_statistic(C_s)

    p_value = float(np.mean(surrogate_L >= observed_L))
    critical_value_95 = float(np.percentile(surrogate_L, 95))

    return observed_L, surrogate_L, p_value, critical_value_95
