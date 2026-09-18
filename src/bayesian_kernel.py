"""Bayesian two-exponent response kernel model.

Implements the power-law kernel G(t) = c0*t^(beta0-1)*exp(-mu*t) + c_inf*t^(beta_inf-1)
and a PyMC NUTS sampler for inferring the five kernel parameters from data.
"""

from typing import Optional, Tuple, Dict, Any
import numpy as np
import pandas as pd
import warnings

# ---------------------------------------------------------------------------
# Pure-NumPy utilities
# ---------------------------------------------------------------------------

def build_lag_matrix(xi: np.ndarray, L: int) -> np.ndarray:
    """Build causal lag matrix of shape (T-L, L).

    Row *i* (corresponding to observation index t = L+i) contains
    ``xi[t-1], xi[t-2], ..., xi[t-L]`` so that a dot product with a kernel
    weight vector ``g = [G(1), G(2), ..., G(L)]`` gives the convolution value
    at time t.

    Parameters
    ----------
    xi : array of length T
    L  : number of lags

    Returns
    -------
    Phi : ndarray, shape (T-L, L)
    """
    T = len(xi)
    n = T - L
    Phi = np.empty((n, L), dtype=np.float64)
    for l in range(L):
        # column l carries lag l+1: xi[L-1-l], xi[L-l], ..., xi[T-2-l]
        Phi[:, l] = xi[L - 1 - l: T - 1 - l]
    return Phi


def kernel_function(
    t_lags: np.ndarray,
    beta0: float,
    beta_inf: float,
    mu: float,
    c0: float,
    c_inf: float,
) -> np.ndarray:
    """Evaluate the two-exponent kernel G(t) for an array of positive lags.

    G(t) = c0 * t^(beta0-1) * exp(-mu*t) + c_inf * t^(beta_inf-1)

    Parameters
    ----------
    t_lags   : array of positive lag values (t > 0)
    beta0    : short-range power-law exponent (0 < beta0 < 1)
    beta_inf : long-range power-law exponent  (0 < beta_inf < 1)
    mu       : exponential decay rate for the short-range component
    c0       : amplitude of short-range component
    c_inf    : amplitude of long-range component

    Returns
    -------
    G : ndarray, same shape as t_lags
    """
    t = np.asarray(t_lags, dtype=np.float64)
    return c0 * np.power(t, beta0 - 1.0) * np.exp(-mu * t) + c_inf * np.power(t, beta_inf - 1.0)


def build_design_matrix(
    xi: np.ndarray,
    L: int,
    beta0: float,
    beta_inf: float,
    mu: float,
    c0: float,  # noqa: ARG001 – kept for API symmetry; c0/c_inf not applied here
    c_inf: float,  # noqa: ARG001
) -> np.ndarray:
    """Return a design matrix that separates the linear (c0, c_inf) components.

    For fixed nonlinear parameters (beta0, beta_inf, mu) the model is linear
    in c0 and c_inf:

        Y_hat[t] = c0 * phi0[t] + c_inf * phi_inf[t]

    where

        phi0[t]   = sum_{l=0}^{L-1} (l+1)^(beta0-1)   * exp(-mu*(l+1)) * xi[t-l-1]
        phi_inf[t] = sum_{l=0}^{L-1} (l+1)^(beta_inf-1)                 * xi[t-l-1]

    Parameters
    ----------
    xi, L, beta0, beta_inf, mu, c0, c_inf – see module docstring

    Returns
    -------
    Phi_design : ndarray, shape (T-L, 2)
        Column 0 → c0 component; column 1 → c_inf component.
    """
    t_arr = np.arange(1, L + 1, dtype=np.float64)
    g0_weights = np.power(t_arr, beta0 - 1.0) * np.exp(-mu * t_arr)   # (L,)
    ginf_weights = np.power(t_arr, beta_inf - 1.0)                      # (L,)

    Phi = build_lag_matrix(xi, L)  # (T-L, L)
    phi0 = Phi @ g0_weights         # (T-L,)
    phi_inf = Phi @ ginf_weights    # (T-L,)
    return np.column_stack([phi0, phi_inf])


# ---------------------------------------------------------------------------
# Prior helpers
# ---------------------------------------------------------------------------

def _beta_params_from_mean_sd(mean: float, sd: float) -> Tuple[float, float]:
    """Convert Beta mean/SD to (alpha, beta) parameters."""
    kappa = mean * (1.0 - mean) / sd**2 - 1.0
    return mean * kappa, (1.0 - mean) * kappa


def compute_prior_sd_admissible(param: str) -> float:
    """Return analytical prior SD for the 'admissible' prior specification.

    Parameters
    ----------
    param : one of 'beta0', 'beta_inf', 'c0', 'c_inf', 'mu', 'sigma_eps'

    Returns
    -------
    sd : float
    """
    if param in ("beta0", "beta_inf"):
        # Beta(5.83, 2.50)
        a, b = 5.83, 2.50
        return np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1.0)))
    elif param in ("c0", "c_inf"):
        # HalfNormal(sigma=5): SD = 5 * sqrt(1 - 2/pi)
        return 5.0 * np.sqrt(1.0 - 2.0 / np.pi)
    elif param == "mu":
        # HalfNormal(sigma=0.5)
        return 0.5 * np.sqrt(1.0 - 2.0 / np.pi)
    elif param == "sigma_eps":
        # HalfNormal(sigma=1)
        return 1.0 * np.sqrt(1.0 - 2.0 / np.pi)
    else:
        raise ValueError(f"Unknown parameter: {param}")


def compute_shrinkage(posterior_sd: float, prior_sd: float) -> float:
    """Return shrinkage ratio = posterior_sd / prior_sd.

    Values near 1 indicate no learning; values near 0 indicate strong data
    information relative to the prior.
    """
    return posterior_sd / prior_sd


# ---------------------------------------------------------------------------
# PyMC model
# ---------------------------------------------------------------------------

def fit_bayesian_kernel_pymc(
    Y: np.ndarray,
    xi: np.ndarray,
    L: int = 100,
    prior_spec: str = "admissible",
    n_samples: int = 2000,
    n_tune: int = 1000,
    target_accept: float = 0.9,
    seed: int = 42,
    chains: int = 2,
    progressbar: bool = False,
) -> Dict[str, Any]:
    """Fit the two-exponent kernel model with Bayesian NUTS sampling.

    Model
    -----
    Y[L+t] = c0 * sum_{l=0}^{L-1} (l+1)^(beta0-1) exp(-mu*(l+1)) xi[L-1-l+t]
           + c_inf * sum_{l=0}^{L-1} (l+1)^(beta_inf-1) xi[L-1-l+t]
           + eps_t,    eps_t ~ N(0, sigma_eps^2)

    Parameters
    ----------
    Y          : observed response series, length T
    xi         : driver series, length T
    L          : number of lags
    prior_spec : 'admissible' | 'informative_b0high' | 'uniform'
    n_samples  : posterior draws per chain
    n_tune     : tuning steps per chain
    target_accept : NUTS target acceptance rate
    seed       : random seed
    chains     : number of chains (default 2)
    progressbar: show PyMC progress bar (default False for CI runs)

    Returns
    -------
    dict with keys:
        trace           – arviz.InferenceData
        posterior_stats – {param: {mean, sd, hdi89, eti89}}
        shrinkage       – {param: posterior_sd / prior_sd}
        divergences     – int
        ESS             – {param: ess_bulk}
        Rhat            – {param: rhat}
    """
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    Y = np.asarray(Y, dtype=np.float64)
    xi = np.asarray(xi, dtype=np.float64)
    T = len(xi)

    # Build lag matrix in NumPy (outside the model graph)
    Phi = build_lag_matrix(xi, L)           # (T-L, L)
    Y_obs = Y[L:].copy()                    # (T-L,)

    t_arr = np.arange(1, L + 1, dtype=np.float64)

    with pm.Model() as model:  # noqa: F841
        # ---- priors --------------------------------------------------------
        if prior_spec == "admissible":
            beta0 = pm.Beta("beta0", alpha=5.83, beta=2.50)
            beta_inf = pm.Beta("beta_inf", alpha=5.83, beta=2.50)
            c0 = pm.HalfNormal("c0", sigma=5.0)
            c_inf = pm.HalfNormal("c_inf", sigma=5.0)
            mu = pm.HalfNormal("mu", sigma=0.5)

        elif prior_spec == "informative_b0high":
            a0, b0 = _beta_params_from_mean_sd(0.70, 0.08)
            ai, bi = _beta_params_from_mean_sd(0.25, 0.10)
            beta0 = pm.Beta("beta0", alpha=a0, beta=b0)
            beta_inf = pm.Beta("beta_inf", alpha=ai, beta=bi)
            c0 = pm.HalfNormal("c0", sigma=5.0)
            c_inf = pm.HalfNormal("c_inf", sigma=5.0)
            mu = pm.HalfNormal("mu", sigma=0.5)

        elif prior_spec == "uniform":
            beta0 = pm.Uniform("beta0", lower=0.01, upper=0.99)
            beta_inf = pm.Uniform("beta_inf", lower=0.01, upper=0.99)
            c0 = pm.HalfNormal("c0", sigma=5.0)
            c_inf = pm.HalfNormal("c_inf", sigma=5.0)
            mu = pm.HalfNormal("mu", sigma=0.5)

        else:
            raise ValueError(f"Unknown prior_spec: {prior_spec!r}")

        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)

        # ---- likelihood via pytensor vectorised dot -------------------------
        t_tensor = pt.as_tensor_variable(t_arr)   # (L,)
        Phi_tensor = pt.as_tensor_variable(Phi)   # (T-L, L)

        g0 = c0 * pt.pow(t_tensor, beta0 - 1.0) * pt.exp(-mu * t_tensor)
        g_inf = c_inf * pt.pow(t_tensor, beta_inf - 1.0)
        g = g0 + g_inf                             # (L,)

        mu_Y = pt.dot(Phi_tensor, g)               # (T-L,)

        _ = pm.Normal("Y_obs", mu=mu_Y, sigma=sigma_eps, observed=Y_obs)

        # ---- sampling ------------------------------------------------------
        trace = pm.sample(
            draws=n_samples,
            tune=n_tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=seed,
            progressbar=progressbar,
            return_inferencedata=True,
        )

    # ---- diagnostics -------------------------------------------------------
    param_names = ["beta0", "beta_inf", "c0", "c_inf", "mu", "sigma_eps"]
    summary = az.summary(trace, var_names=param_names, hdi_prob=0.89)

    posterior_stats: Dict[str, Dict[str, Any]] = {}
    shrinkage: Dict[str, float] = {}
    ess: Dict[str, float] = {}
    rhat: Dict[str, float] = {}

    for p in param_names:
        draws = trace.posterior[p].values.flatten()
        mean_val = float(draws.mean())
        sd_val = float(draws.std())
        eti_lo = float(np.percentile(draws, 5.5))
        eti_hi = float(np.percentile(draws, 94.5))

        hdi89 = az.hdi(draws, hdi_prob=0.89)
        posterior_stats[p] = {
            "mean": mean_val,
            "sd": sd_val,
            "hdi89": (float(hdi89[0]), float(hdi89[1])),
            "eti89": (eti_lo, eti_hi),
        }

        try:
            prior_sd = compute_prior_sd_admissible(p)
        except ValueError:
            prior_sd = np.nan
        shrinkage[p] = compute_shrinkage(sd_val, prior_sd) if np.isfinite(prior_sd) else np.nan

        if p in summary.index:
            ess[p] = float(summary.loc[p, "ess_bulk"])
            rhat[p] = float(summary.loc[p, "r_hat"])
        else:
            ess[p] = np.nan
            rhat[p] = np.nan

    divergences = int(trace.sample_stats["diverging"].values.sum())

    return {
        "trace": trace,
        "posterior_stats": posterior_stats,
        "shrinkage": shrinkage,
        "divergences": divergences,
        "ESS": ess,
        "Rhat": rhat,
    }
