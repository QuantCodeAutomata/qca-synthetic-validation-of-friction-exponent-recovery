"""
Experiment 2 – FDT discrimination between athermal and equilibrium GLE.

Both models share the same roughness exponent H = 0.1:
  - Model A (athermal):    alpha_A = 0.6  →  S_Y ~ omega^{-1.2}  (2*alpha_A = 1+2H)
  - Model B (equilibrium): alpha_B = 0.2  →  S_Y ~ omega^{-1.2}  (alpha_B + 1 = 1+2H)

The FDT ratio X_hat(omega) distinguishes the two:
  - Model A: X_hat ~ omega^{alpha-1} (slope ≈ alpha_A - 1 = -0.4)
  - Model B: X_hat ≈ Theta (slope ≈ 0)

Parameters
----------
N = 2^17 = 131072 time steps, 1 realisation each
lambda_ = 0.1
n_bins  = 60 for log-binning

Outputs
-------
results/exp2_results.csv   – OLS slopes and log-spreads
results/exp2_figure.png    – response spectra (left) + FDT ratio (right)
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.fdt_analysis import (
    compute_fdt_slope,
    estimate_fdt_ratio,
    generate_athermal_trajectory,
    generate_equilibrium_trajectory,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def main() -> None:
    print("=" * 65)
    print("Experiment 2: FDT discrimination")
    print("=" * 65)

    N = 2 ** 17
    lambda_ = 0.1
    alpha_A = 0.6    # athermal
    alpha_B = 0.2    # equilibrium
    n_bins = 60
    seed = 42

    print(f"  N        = 2^17 = {N}")
    print(f"  alpha_A  = {alpha_A}  (athermal,    S_Y ~ omega^-1.2)")
    print(f"  alpha_B  = {alpha_B}  (equilibrium, S_Y ~ omega^-1.2)")
    print(f"  lambda_  = {lambda_}")
    print(f"  n_bins   = {n_bins}")
    print(f"  seed     = {seed}")
    print()

    # ------------------------------------------------------------------
    # Generate trajectories
    # ------------------------------------------------------------------
    print("Generating athermal trajectory (Model A) …")
    Y_A = generate_athermal_trajectory(N, alpha_A, lambda_=lambda_, seed=seed)

    print("Generating equilibrium trajectory (Model B) …")
    Y_B = generate_equilibrium_trajectory(N, alpha_B, lambda_=lambda_, seed=seed + 1)

    # ------------------------------------------------------------------
    # Estimate FDT ratio
    # ------------------------------------------------------------------
    print("Estimating FDT ratio …")
    omega_A, Xhat_A = estimate_fdt_ratio(Y_A, alpha_A, lambda_=lambda_, n_bins=n_bins)
    omega_B, Xhat_B = estimate_fdt_ratio(Y_B, alpha_B, lambda_=lambda_, n_bins=n_bins)

    slope_A, intercept_A, r2_A = compute_fdt_slope(omega_A, Xhat_A)
    slope_B, intercept_B, r2_B = compute_fdt_slope(omega_B, Xhat_B)

    log_spread_A = float(np.log(Xhat_A.max()) - np.log(Xhat_A.min()))
    log_spread_B = float(np.log(Xhat_B.max()) - np.log(Xhat_B.min()))

    print(f"\nModel A (athermal, alpha={alpha_A}):")
    print(f"  OLS slope  = {slope_A:.4f}  (expected ≈ {alpha_A - 1:.2f})")
    print(f"  R^2        = {r2_A:.4f}")
    print(f"  log-spread = {log_spread_A:.4f}")

    print(f"\nModel B (equilibrium, alpha={alpha_B}):")
    print(f"  OLS slope  = {slope_B:.4f}  (expected ≈ 0)")
    print(f"  R^2        = {r2_B:.4f}")
    print(f"  log-spread = {log_spread_B:.4f}")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    records = [
        {
            "model": "A_athermal",
            "alpha": alpha_A,
            "slope": slope_A,
            "intercept": intercept_A,
            "r_squared": r2_A,
            "log_spread": log_spread_A,
        },
        {
            "model": "B_equilibrium",
            "alpha": alpha_B,
            "slope": slope_B,
            "intercept": intercept_B,
            "r_squared": r2_B,
            "log_spread": log_spread_B,
        },
    ]
    df = pd.DataFrame(records)
    csv_path = os.path.join(RESULTS_DIR, "exp2_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    sns.set_theme(style="whitegrid", font_scale=1.1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    freqs_plot = np.logspace(np.log10(omega_A[0]), np.log10(omega_A[-1]), 300)

    def response_sq(omega: np.ndarray, alpha: float) -> np.ndarray:
        denom = (
            lambda_ ** 2
            + omega ** (2 * alpha)
            + 2 * lambda_ * omega ** alpha * np.cos(alpha * np.pi / 2)
        )
        return 1.0 / denom

    # Left: overlapping response spectra
    ax = axes[0]
    ax.loglog(
        freqs_plot,
        response_sq(freqs_plot, alpha_A),
        label=rf"Model A: $|G(i\omega)|^2$, $\alpha={alpha_A}$",
    )
    ax.loglog(
        freqs_plot,
        response_sq(freqs_plot, alpha_B),
        label=rf"Model B: $|G(i\omega)|^2$, $\alpha={alpha_B}$",
        linestyle="--",
    )
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$|G(i\omega)|^2$")
    ax.set_title("Response Spectra")
    ax.legend()

    # Right: FDT ratio
    ax = axes[1]
    ax.loglog(omega_A, Xhat_A, "o", markersize=3, label=rf"Model A (athermal, $\alpha={alpha_A}$)")
    ax.loglog(omega_B, Xhat_B, "s", markersize=3, label=rf"Model B (equilib., $\alpha={alpha_B}$)")

    # OLS fits
    omega_fit = np.array([omega_A[0], omega_A[-1]])
    ax.loglog(
        omega_fit,
        np.exp(intercept_A) * omega_fit ** slope_A,
        "b--",
        linewidth=1.2,
        label=f"A fit: slope={slope_A:.2f}",
    )
    omega_fit_B = np.array([omega_B[0], omega_B[-1]])
    ax.loglog(
        omega_fit_B,
        np.exp(intercept_B) * omega_fit_B ** slope_B,
        "r--",
        linewidth=1.2,
        label=f"B fit: slope={slope_B:.2f}",
    )
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\hat{X}(\omega)$")
    ax.set_title("FDT Ratio")
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp2_figure.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Figure saved to {fig_path}")


if __name__ == "__main__":
    main()
