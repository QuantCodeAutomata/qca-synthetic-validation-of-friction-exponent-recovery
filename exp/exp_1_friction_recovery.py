"""
Experiment 1 – Friction-exponent recovery under GLE spectral simulation.

Evaluates the bias, standard deviation, and N^{-1/2} scaling of the
log-periodogram estimator of alpha across two true values and five
sample sizes.

Parameters
----------
alpha_values : [0.6, 0.7]
N_list       : [2^16, 2^17, 2^18, 2^19, 2^20]
n_mc         : 40 replications per (alpha, N)
band_frac    : (0.1, 0.5) high-frequency band for OLS
lambda_      : 0.1
base_seed    : 42

Outputs
-------
results/exp1_results.csv   – summary statistics table
results/exp1_figure.png    – alpha_hat vs N (left), SD vs N (right)
"""

from __future__ import annotations

import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Allow running from repo root or exp/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.gle_simulation import run_mc_friction_recovery

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def main() -> None:
    # ------------------------------------------------------------------
    # Reproducibility log
    # ------------------------------------------------------------------
    print("=" * 65)
    print("Experiment 1: Friction-exponent recovery")
    print("=" * 65)
    print(f"  alpha_values : [0.6, 0.7]")
    print(f"  N_list       : [2^16, 2^17, 2^18, 2^19, 2^20]")
    print(f"  n_mc         : 40")
    print(f"  band_frac    : (0.1, 0.5)")
    print(f"  lambda_      : 0.1")
    print(f"  base_seed    : 42")
    print()

    alpha_values = [0.6, 0.7]
    N_list = [2 ** 16, 2 ** 17, 2 ** 18, 2 ** 19, 2 ** 20]
    n_mc = 40
    band_frac = (0.1, 0.5)
    lambda_ = 0.1
    base_seed = 42

    records = []
    all_results: dict[float, dict] = {}

    for alpha in alpha_values:
        print(f"Running MC for alpha = {alpha} …", flush=True)
        t0 = time.time()
        res = run_mc_friction_recovery(
            alpha=alpha,
            N_list=N_list,
            n_mc=n_mc,
            band_frac=band_frac,
            lambda_=lambda_,
            base_seed=base_seed,
        )
        all_results[alpha] = res
        elapsed = time.time() - t0
        print(f"  Done in {elapsed:.1f}s")

        for i, N in enumerate(N_list):
            records.append(
                {
                    "alpha_true": alpha,
                    "N": N,
                    "log2N": int(np.log2(N)),
                    "mean_hat": res["mean"][i],
                    "bias": res["bias"][i],
                    "std": res["std"][i],
                    "ci95_lo": res["ci95_lo"][i],
                    "ci95_hi": res["ci95_hi"][i],
                }
            )

    df = pd.DataFrame(records)
    csv_path = os.path.join(RESULTS_DIR, "exp1_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    print(df.to_string(index=False))

    # ------------------------------------------------------------------
    # Check N^{-0.5} scaling via log-log OLS
    # ------------------------------------------------------------------
    print("\n--- N^{-0.5} scaling check (log-log slope should ≈ -0.5) ---")
    for alpha in alpha_values:
        res = all_results[alpha]
        log_N = np.log(N_list)
        log_sd = np.log(res["std"])
        X = np.column_stack([log_N, np.ones(len(N_list))])
        slope, *_ = np.linalg.lstsq(X, log_sd, rcond=None)
        print(f"  alpha={alpha}: slope = {slope[0]:.3f}  (expected ≈ -0.50)")

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    sns.set_theme(style="whitegrid", font_scale=1.1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    palette = sns.color_palette("colorblind", len(alpha_values))

    log2_N = [int(np.log2(N)) for N in N_list]

    # Left panel: alpha_hat vs N with 95% CI
    ax = axes[0]
    for idx, alpha in enumerate(alpha_values):
        res = all_results[alpha]
        ax.plot(
            log2_N,
            res["mean"],
            marker="o",
            label=rf"$\alpha = {alpha}$",
            color=palette[idx],
        )
        ax.fill_between(
            log2_N,
            res["ci95_lo"],
            res["ci95_hi"],
            alpha=0.25,
            color=palette[idx],
        )
        ax.axhline(alpha, linestyle="--", color=palette[idx], linewidth=0.8)
    ax.set_xlabel(r"$\log_2 N$")
    ax.set_ylabel(r"$\hat{\alpha}$")
    ax.set_title(r"Mean $\hat{\alpha}$ with 95 % CI")
    ax.legend()

    # Right panel: SD vs N (log-log scale)
    ax = axes[1]
    for idx, alpha in enumerate(alpha_values):
        res = all_results[alpha]
        ax.loglog(
            N_list,
            res["std"],
            marker="s",
            label=rf"$\alpha = {alpha}$",
            color=palette[idx],
        )
    # Reference line N^{-0.5}
    N_arr = np.array(N_list, dtype=float)
    ref = res["std"][0] * np.sqrt(N_list[0] / N_arr)
    ax.loglog(N_arr, ref, "k--", linewidth=0.9, label=r"$N^{-1/2}$ reference")
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"$\mathrm{SD}(\hat{\alpha})$")
    ax.set_title(r"SD of $\hat{\alpha}$ vs $N$ (log-log)")
    ax.legend()

    fig.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp1_figure.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"\nFigure saved to {fig_path}")


if __name__ == "__main__":
    main()
