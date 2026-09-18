"""
Generalized Langevin Equation (GLE) simulation and friction exponent estimation.

Overdamped GLE with power-law memory kernel:
    K(t) = t^{-alpha} / Gamma(1-alpha),  0 < alpha < 1

Response in Laplace domain:  G(z) = (z^alpha + lambda)^{-1}
PSD of the position process:  S_Y(omega) ∝ |G(i*omega)|^2
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.stats import t as t_dist


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate_gle_spectral(
    N: int,
    alpha: float,
    lambda_: float = 0.1,
    sigma: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate overdamped GLE via spectral synthesis.

    The target PSD is
        S_Y(omega) ∝ |G(i*omega)|^2
                   = 1 / (lambda^2 + omega^{2*alpha}
                          + 2*lambda*omega^alpha * cos(alpha*pi/2))

    Strategy
    --------
    1. Generate unit white noise in time domain.
    2. rfft → frequency domain.
    3. Multiply by sqrt(S_Y(omega)) (spectral shaping).
    4. irfft → real time series of length N.

    Parameters
    ----------
    N : int
        Number of time steps.
    alpha : float
        Memory exponent, 0 < alpha < 1.
    lambda_ : float
        Relaxation rate (regularises the DC singularity).
    sigma : float
        Overall noise amplitude.
    seed : int or None
        RNG seed for reproducibility.

    Returns
    -------
    np.ndarray, shape (N,)
        Simulated position trajectory.
    """
    rng = np.random.default_rng(seed)

    # White noise → frequency domain
    w = rng.standard_normal(N)
    W = np.fft.rfft(w)

    # Frequencies: omega in [0, pi] (rad per sample, d=1)
    freqs = np.fft.rfftfreq(N, d=1.0)          # in [0, 0.5]
    omega = 2.0 * np.pi * freqs                 # in [0, pi]

    # |G(i*omega)|^2 — handle DC separately to avoid divide-by-zero
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = (
            lambda_ ** 2
            + omega ** (2.0 * alpha)
            + 2.0 * lambda_ * omega ** alpha * np.cos(alpha * np.pi / 2.0)
        )
        S = np.where(omega > 0.0, sigma ** 2 / denom, 0.0)

    # Spectral shaping and back-transform
    Y_hat = W * np.sqrt(S)
    Y = np.fft.irfft(Y_hat, n=N)
    return Y


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------


def estimate_friction_exponent(
    Y: np.ndarray,
    band_frac: tuple[float, float] = (0.1, 0.5),
) -> float:
    """Estimate the memory exponent alpha from the log-periodogram slope.

    At high frequencies the GLE PSD satisfies
        S_Y(omega) ~ omega^{-2*alpha}
    so a log-log regression of S on omega in the high-frequency band gives
        slope ≈ -2*alpha  ⟹  alpha_hat = -slope / 2.

    Parameters
    ----------
    Y : np.ndarray, shape (N,)
        Observed trajectory.
    band_frac : tuple of float
        Fraction of Nyquist frequency defining the fitting band,
        e.g. (0.1, 0.5) uses the top 10–50 % of [0, 0.5 * fs].

    Returns
    -------
    float
        Estimated alpha_hat.
    """
    freqs, psd = signal.periodogram(Y, fs=1.0, window="boxcar", scaling="density")

    # Select high-frequency band (skip DC)
    n_freq = len(freqs)
    lo = int(band_frac[0] * n_freq)
    hi = int(band_frac[1] * n_freq)
    mask = (freqs[lo:hi] > 0) & (psd[lo:hi] > 0)
    log_omega = np.log(2.0 * np.pi * freqs[lo:hi][mask])
    log_psd = np.log(psd[lo:hi][mask])

    # OLS: log_psd = slope * log_omega + intercept
    X = np.column_stack([log_omega, np.ones_like(log_omega)])
    coeffs, *_ = np.linalg.lstsq(X, log_psd, rcond=None)
    slope = coeffs[0]

    return -slope / 2.0


# ---------------------------------------------------------------------------
# Monte Carlo experiment
# ---------------------------------------------------------------------------


def run_mc_friction_recovery(
    alpha: float,
    N_list: list[int],
    n_mc: int = 40,
    band_frac: tuple[float, float] = (0.1, 0.5),
    lambda_: float = 0.1,
    base_seed: int = 42,
) -> dict:
    """Monte Carlo study of friction-exponent recovery across sample sizes.

    For each N in *N_list* and each of *n_mc* replications, a trajectory is
    simulated with :func:`simulate_gle_spectral` and alpha is estimated with
    :func:`estimate_friction_exponent`.

    Parameters
    ----------
    alpha : float
        True memory exponent.
    N_list : list of int
        Sample sizes to evaluate.
    n_mc : int
        Number of Monte Carlo replications per (alpha, N) pair.
    band_frac : tuple of float
        High-frequency band for the log-periodogram regression.
    lambda_ : float
        Relaxation rate passed to the simulator.
    base_seed : int
        Base seed; each replication gets seed ``base_seed + i``.

    Returns
    -------
    dict with keys
        'N'          – list of sample sizes
        'alpha_true' – true alpha
        'alpha_hats' – ndarray of shape (len(N_list), n_mc)
        'mean'       – ndarray of shape (len(N_list),)
        'bias'       – ndarray of shape (len(N_list),)
        'std'        – ndarray of shape (len(N_list),)
        'ci95_lo'    – ndarray of shape (len(N_list),)
        'ci95_hi'    – ndarray of shape (len(N_list),)
    """
    alpha_hats = np.zeros((len(N_list), n_mc))

    for i, N in enumerate(N_list):
        for j in range(n_mc):
            seed = base_seed + j * 10_000 + i
            Y = simulate_gle_spectral(N, alpha, lambda_=lambda_, seed=seed)
            alpha_hats[i, j] = estimate_friction_exponent(Y, band_frac=band_frac)

    mean = alpha_hats.mean(axis=1)
    bias = mean - alpha
    std = alpha_hats.std(axis=1, ddof=1)

    # 95 % CI for the mean via t-distribution
    t_crit = t_dist.ppf(0.975, df=n_mc - 1)
    se = std / np.sqrt(n_mc)
    ci95_lo = mean - t_crit * se
    ci95_hi = mean + t_crit * se

    return {
        "N": N_list,
        "alpha_true": alpha,
        "alpha_hats": alpha_hats,
        "mean": mean,
        "bias": bias,
        "std": std,
        "ci95_lo": ci95_lo,
        "ci95_hi": ci95_hi,
    }
