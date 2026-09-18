"""
Experiment 3 – Statistical power of the FDT-ratio test.

For each sample size N, we draw 600 replications from each of:
  - H0 (null, equilibrium): alpha_B = 0.2
  - H1 (alternative, athermal): alpha_A = 0.6

Test statistics per replication:
  - s_hat   : OLS slope of log(X_hat) on log(omega)
  - spread  : log(max X_hat) - log(min X_hat)

Critical values are the 5th percentile of the null slope distribution
(left-tail test: reject if s_hat < cv_slope) and the 95th percentile
of the null spread distribution (right-tail test: reject if spread > cv_spread).

Power = fraction of alternative replications that reject H0.

Uses joblib for parallelisation.

Parameters
----------
N_list    : [1024, 4096, 16384, 65536]
n_rep     : 600
alpha_B   : 0.2  (equilibrium / null)
alpha_A   : 0.6  (athermal / alternative)
lambda_   : 0.1
n_bins    : 40
band_frac : (0.1, 0.5)
base_seed : 0

Outputs
-------
results/exp3_results.csv   – power table (Table 6 analogue)
results/exp3_figure.png    – slope distributions per N
"""

from __future__ import annotations

import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.fdt_analysis import (
    compute_fdt_slope,
    estimate_fdt_ratio,
    generate_athermal_trajectory,
    generate_equilibrium_trajectory,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Single-replication worker
# ---------------------------------------------------------------------------


def _one_rep(
    N: int,
    alpha_null: float,
    alpha_alt: float,
    lambda_: float,
    n_bins: int,
    seed_null: int,
    seed_alt: int,
) -> dict:
    """Compute test statistics for one replication under both hypotheses."""
    Y_null = generate_equilibrium_trajectory(N, alpha_null, lambda_=lambda_, seed=seed_null)
    Y_alt = generate_athermal_trajectory(N, alpha_alt, lambda_=lambda_, seed=seed_alt)

    def stats(Y: np.ndarray, alpha: float) -> tuple[float, float]:
        try:
            omega, Xhat = estimate_fdt_ratio(Y, alpha, lambda_=lambda_, n_bins=n_bins)
            if len(Xhat) < 3:
                return np.nan, np.nan
            slope, *_ = compute_fdt_slope(omega, Xhat)
            spread = float(np.log(Xhat.max()) - np.log(Xhat.min()))
        except Exception:
            return np.nan, np.nan
        return slope, spread

    s_null, sp_null = stats(Y_null, alpha_null)
    s_alt, sp_alt = stats(Y_alt, alpha_alt)

    return {
        "s_null": s_null,
        "sp_null": sp_null,
        "s_alt": s_alt,
        "sp_alt": sp_alt,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("=" * 65)
    print("Experiment 3: FDT-ratio test power")
    print("=" * 65)

    N_list = [1024, 4096, 16384, 65536]
    n_rep = 600
    alpha_null = 0.2    # equilibrium (H0)
    alpha_alt = 0.6     # athermal (H1)
    lambda_ = 0.1
    n_bins = 40
    base_seed = 0
    alpha_level = 0.05  # nominal size

    print(f"  N_list     : {N_list}")
    print(f"  n_rep      : {n_rep}")
    print(f"  alpha_null : {alpha_null}  (equilibrium H0)")
    print(f"  alpha_alt  : {alpha_alt}   (athermal H1)")
    print(f"  lambda_    : {lambda_}")
    print(f"  n_bins     : {n_bins}")
    print(f"  base_seed  : {base_seed}")
    print()

    records = []
    all_slopes: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for N in N_list:
        print(f"N = {N} … ", end="", flush=True)
        t0 = time.time()

        seeds_null = base_seed + np.arange(n_rep, dtype=int) * 2
        seeds_alt = base_seed + np.arange(n_rep, dtype=int) * 2 + 1

        results = Parallel(n_jobs=-1)(
            delayed(_one_rep)(N, alpha_null, alpha_alt, lambda_, n_bins, int(sn), int(sa))
            for sn, sa in zip(seeds_null, seeds_alt)
        )

        s_null_arr = np.array([r["s_null"] for r in results])
        sp_null_arr = np.array([r["sp_null"] for r in results])
        s_alt_arr = np.array([r["s_alt"] for r in results])
        sp_alt_arr = np.array([r["sp_alt"] for r in results])

        # Drop NaNs
        valid_null = np.isfinite(s_null_arr) & np.isfinite(sp_null_arr)
        valid_alt = np.isfinite(s_alt_arr) & np.isfinite(sp_alt_arr)
        s_null_arr = s_null_arr[valid_null]
        sp_null_arr = sp_null_arr[valid_null]
        s_alt_arr = s_alt_arr[valid_alt]
        sp_alt_arr = sp_alt_arr[valid_alt]

        # Critical values from null (alpha-level)
        cv_slope = float(np.nanpercentile(s_null_arr, 100 * alpha_level))   # left tail
        cv_spread = float(np.nanpercentile(sp_null_arr, 100 * (1 - alpha_level)))  # right tail

        # Power
        power_slope = float(np.mean(s_alt_arr < cv_slope))
        power_spread = float(np.mean(sp_alt_arr > cv_spread))

        # Null SD of slope
        null_sd_slope = float(np.nanstd(s_null_arr, ddof=1))

        elapsed = time.time() - t0
        print(f"done in {elapsed:.1f}s")
        print(
            f"  cv_slope={cv_slope:.4f}, power_slope={power_slope:.3f}  |  "
            f"cv_spread={cv_spread:.4f}, power_spread={power_spread:.3f}  |  "
            f"null SD={null_sd_slope:.4f}"
        )

        all_slopes[N] = (s_null_arr, s_alt_arr)
        records.append(
            {
                "N": N,
                "null_mean_slope": float(np.nanmean(s_null_arr)),
                "null_sd_slope": null_sd_slope,
                "cv_slope_5pct": cv_slope,
                "cv_spread_95pct": cv_spread,
                "power_slope_test": power_slope,
                "power_spread_test": power_spread,
                "alt_mean_slope": float(np.nanmean(s_alt_arr)),
                "n_null_valid": int(valid_null.sum()),
                "n_alt_valid": int(valid_alt.sum()),
            }
        )

    df = pd.DataFrame(records)
    csv_path = os.path.join(RESULTS_DIR, "exp3_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    print(df[["N", "null_sd_slope", "cv_slope_5pct", "power_slope_test", "power_spread_test"]].to_string(index=False))

    # ------------------------------------------------------------------
    # Figure: slope distributions per N
    # ------------------------------------------------------------------
    sns.set_theme(style="whitegrid", font_scale=1.0)
    n_rows = 2
    n_cols = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 8))
    axes = axes.ravel()

    for idx, N in enumerate(N_list):
        ax = axes[idx]
        s_null_arr, s_alt_arr = all_slopes[N]
        ax.hist(s_null_arr, bins=40, alpha=0.6, density=True, label="H0 (equil.)", color="steelblue")
        ax.hist(s_alt_arr, bins=40, alpha=0.6, density=True, label="H1 (athermal)", color="tomato")
        cv = float(np.nanpercentile(s_null_arr, 100 * alpha_level))
        ax.axvline(cv, color="k", linestyle="--", linewidth=1.2, label=f"5% CV={cv:.2f}")
        ax.set_title(f"N = {N}")
        ax.set_xlabel(r"$\hat{s}$ (FDT slope)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    fig.suptitle("FDT-ratio slope distributions (H0 vs H1)", fontsize=13)
    fig.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp3_figure.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Figure saved to {fig_path}")


if __name__ == "__main__":
    main()
