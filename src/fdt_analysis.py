"""
Fluctuation-Dissipation Theorem (FDT) analysis for GLE trajectories.

Two trajectory models are considered:
- Athermal: driven by white noise → S_Y(omega) ∝ |G(i*omega)|^2 ∝ omega^{-2*alpha}
- Equilibrium: driven by FDT-consistent coloured noise →
    S_Y(omega) ∝ Re[K_hat(i*omega)] * |G(i*omega)|^2 ∝ omega^{-(alpha+1)}

The FDT ratio X_hat(omega) = Re[K_hat]*|R|^2 / S_Y_hat(omega) is constant (=Theta)
under equilibrium but frequency-dependent under athermal forcing.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from src.gle_simulation import simulate_gle_spectral


# ---------------------------------------------------------------------------
# Spectrum helpers
# ---------------------------------------------------------------------------


def _response_sq(omega: np.ndarray, alpha: float, lambda_: float) -> np.ndarray:
    """Return |G(i*omega)|^2 = 1/(lambda^2 + omega^{2*alpha} + 2*lambda*omega^alpha*cos(alpha*pi/2))."""
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = (
            lambda_ ** 2
            + omega ** (2.0 * alpha)
            + 2.0 * lambda_ * omega ** alpha * np.cos(alpha * np.pi / 2.0)
        )
        return np.where(omega > 0.0, 1.0 / denom, 0.0)


def _re_k_hat(omega: np.ndarray, alpha: float) -> np.ndarray:
    """Re[K_hat(i*omega)] for K(t) = t^{-alpha}/Gamma(1-alpha).

    Derived from the one-sided Fourier transform:
        K_hat(omega) = omega^{alpha-1} * exp(-i*(1-alpha)*pi/2)
    so Re[K_hat] = omega^{alpha-1} * cos((1-alpha)*pi/2) = omega^{alpha-1} * sin(alpha*pi/2).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        coeff = np.cos((1.0 - alpha) * np.pi / 2.0)   # = sin(alpha*pi/2)
        return np.where(omega > 0.0, omega ** (alpha - 1.0) * coeff, 0.0)


# ---------------------------------------------------------------------------
# Trajectory generators
# ---------------------------------------------------------------------------


def generate_athermal_trajectory(
    N: int,
    alpha: float,
    lambda_: float = 0.1,
    seed: int | None = None,
) -> np.ndarray:
    """Generate an athermal (white-noise-driven) GLE trajectory.

    Delegates to :func:`src.gle_simulation.simulate_gle_spectral`.

    Parameters
    ----------
    N : int
        Number of time steps.
    alpha : float
        Memory exponent.
    lambda_ : float
        Relaxation rate.
    seed : int or None
        RNG seed.

    Returns
    -------
    np.ndarray, shape (N,)
        Athermal trajectory.
    """
    return simulate_gle_spectral(N, alpha, lambda_=lambda_, seed=seed)


def generate_equilibrium_trajectory(
    N: int,
    alpha: float,
    Theta: float = 1.0,
    lambda_: float = 0.1,
    seed: int | None = None,
) -> np.ndarray:
    """Generate an equilibrium (FDT-consistent) GLE trajectory.

    Under equilibrium the noise covariance equals Theta times the friction
    kernel, so S_noise(omega) ∝ Re[K_hat(i*omega)] ∝ omega^{alpha-1}.
    The position PSD is then
        S_Y(omega) = Theta * Re[K_hat] * |G(i*omega)|^2
                   ∝ omega^{alpha-1} / (lambda^2 + omega^{2*alpha}
                     + 2*lambda*omega^alpha*cos(alpha*pi/2)).

    Implementation via spectral synthesis:
    1. White noise → rfft.
    2. Shape by sqrt(S_Y_eq(omega)).
    3. irfft → real trajectory.

    Parameters
    ----------
    N : int
        Number of time steps.
    alpha : float
        Memory exponent, 0 < alpha < 1.
    Theta : float
        Effective temperature.
    lambda_ : float
        Relaxation rate.
    seed : int or None
        RNG seed.

    Returns
    -------
    np.ndarray, shape (N,)
        Equilibrium trajectory.
    """
    rng = np.random.default_rng(seed)

    w = rng.standard_normal(N)
    W = np.fft.rfft(w)

    freqs = np.fft.rfftfreq(N, d=1.0)
    omega = 2.0 * np.pi * freqs

    Re_K = _re_k_hat(omega, alpha)          # ∝ omega^{alpha-1} * sin(alpha*pi/2)
    R2 = _response_sq(omega, alpha, lambda_)

    S_eq = Theta * Re_K * R2
    S_eq = np.where(omega > 0.0, S_eq, 0.0)

    Y_hat = W * np.sqrt(np.maximum(S_eq, 0.0))
    Y = np.fft.irfft(Y_hat, n=N)
    return Y


# ---------------------------------------------------------------------------
# FDT ratio estimation
# ---------------------------------------------------------------------------


def estimate_fdt_ratio(
    Y: np.ndarray,
    alpha: float,
    lambda_: float = 0.1,
    n_bins: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the frequency-resolved FDT ratio X_hat(omega).

    X_hat(omega) = Re[K_hat(i*omega)] * |R(i*omega)|^2 / S_Y_hat(omega)

    Under equilibrium this is Theta (constant); under athermal driving it
    scales as omega^{alpha-1}.  Log-bin averaging is used to reduce variance.

    Parameters
    ----------
    Y : np.ndarray, shape (N,)
        Observed trajectory.
    alpha : float
        Memory exponent used for the theoretical filter.
    lambda_ : float
        Relaxation rate.
    n_bins : int
        Number of logarithmic frequency bins.

    Returns
    -------
    omega_centers : np.ndarray, shape (n_bins,)
        Geometric centres of the frequency bins.
    X_hat_binned : np.ndarray, shape (n_bins,)
        Log-bin-averaged FDT ratio.
    """
    N = len(Y)
    freqs, psd = signal.periodogram(Y, fs=1.0, window="boxcar", scaling="density")
    omega = 2.0 * np.pi * freqs

    # Skip DC (omega=0)
    mask = omega > 0.0
    omega = omega[mask]
    psd = psd[mask]

    Re_K = _re_k_hat(omega, alpha)
    R2 = _response_sq(omega, alpha, lambda_)

    with np.errstate(divide="ignore", invalid="ignore"):
        X_hat = np.where(psd > 0.0, Re_K * R2 / psd, np.nan)

    # Logarithmic binning using geometric mean (mean of log X_hat).
    # Arithmetic mean of Re_K*R2/psd is biased for log-log slope estimation
    # because periodogram ordinates are chi-squared distributed.
    omega_lo, omega_hi = omega[0], omega[-1]
    bin_edges = np.logspace(np.log10(omega_lo), np.log10(omega_hi), n_bins + 1)
    omega_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])  # geometric mean

    X_hat_binned = np.full(n_bins, np.nan)
    for b in range(n_bins):
        in_bin = (omega >= bin_edges[b]) & (omega < bin_edges[b + 1])
        vals = X_hat[in_bin]
        finite = vals[np.isfinite(vals) & (vals > 0)]
        if len(finite) > 0:
            # Geometric mean for unbiased log-slope estimation
            X_hat_binned[b] = np.exp(np.mean(np.log(finite)))

    # Drop empty bins
    valid = np.isfinite(X_hat_binned) & (X_hat_binned > 0)
    return omega_centers[valid], X_hat_binned[valid]


def compute_fdt_slope(
    omega: np.ndarray,
    X_hat: np.ndarray,
) -> tuple[float, float, float]:
    """OLS regression of log(X_hat) on log(omega).

    Under equilibrium the slope should be ≈ 0; under athermal forcing
    the slope is ≈ alpha - 1 < 0.

    Parameters
    ----------
    omega : np.ndarray
        Frequency centres (positive).
    X_hat : np.ndarray
        Estimated FDT ratio at each frequency centre.

    Returns
    -------
    slope : float
    intercept : float
    r_squared : float
    """
    mask = (omega > 0.0) & (X_hat > 0.0)
    log_o = np.log(omega[mask])
    log_X = np.log(X_hat[mask])

    X_mat = np.column_stack([log_o, np.ones_like(log_o)])
    coeffs, *_ = np.linalg.lstsq(X_mat, log_X, rcond=None)
    slope, intercept = coeffs

    y_pred = X_mat @ coeffs
    ss_res = np.sum((log_X - y_pred) ** 2)
    ss_tot = np.sum((log_X - log_X.mean()) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return float(slope), float(intercept), float(r_squared)
