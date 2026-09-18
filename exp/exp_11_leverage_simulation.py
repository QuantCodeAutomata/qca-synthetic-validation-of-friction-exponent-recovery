"""
Experiment 11 – Leverage-effect parameter sweep.

Sweeps over coupling strength g and correlation rho, reporting the
stationary mean and std of V = exp(Y) as percentage changes from the
baseline (g=0, rho=0).

Parameters
----------
kappa    : 3
nu       : 1
eta      : 25
mu_Y     : log(0.04)  (exp(mu_Y) = 0.04)
g_values : [0, 1, 3, 6]
rho_values: [0, -0.3, -0.6, -0.9]
T        : 500 000 steps
dt       : 0.01
burn_frac: 0.3
n_seeds  : 3  (averaged for stability)

Outputs
-------
results/exp11_results.csv  – full sweep table
results/exp11_figure.png   – heatmaps of mean_V and std_V
"""

from __future__ import annotations

import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.leverage_analysis import run_leverage_sweep

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def main() -> None:
    print("=" * 65)
    print("Experiment 11: Leverage-effect sweep")
    print("=" * 65)

    kappa = 3.0
    nu = 1.0
    eta = 25.0
    mu_Y = float(np.log(0.04))
    g_values = [0.0, 1.0, 3.0, 6.0]
    rho_values = [0.0, -0.3, -0.6, -0.9]
    T = 500_000
    dt = 0.01
    n_seeds = 3
    burn_frac = 0.3

    print(f"  kappa      = {kappa}")
    print(f"  nu         = {nu}")
    print(f"  eta        = {eta}")
    print(f"  exp(mu_Y)  = 0.04  (mu_Y = {mu_Y:.4f})")
    print(f"  g_values   = {g_values}")
    print(f"  rho_values = {rho_values}")
    print(f"  T          = {T}")
    print(f"  dt         = {dt}")
    print(f"  n_seeds    = {n_seeds}")
    print(f"  burn_frac  = {burn_frac}")
    print()

    t0 = time.time()
    df = run_leverage_sweep(
        g_values=g_values,
        rho_values=rho_values,
        T=T,
        dt=dt,
        kappa=kappa,
        nu=nu,
        eta=eta,
        mu_Y=mu_Y,
        n_seeds=n_seeds,
    )
    elapsed = time.time() - t0
    print(f"Sweep completed in {elapsed:.1f}s")

    csv_path = os.path.join(RESULTS_DIR, "exp11_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")
    print(df.to_string(index=False))

    # ------------------------------------------------------------------
    # Heatmaps
    # ------------------------------------------------------------------
    sns.set_theme(style="white", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, col, title in [
        (axes[0], "mean_V", r"Stationary $\mathrm{E}[V]$"),
        (axes[1], "std_V", r"Stationary $\mathrm{SD}(V)$"),
    ]:
        pivot = df.pivot(index="rho", columns="g", values=col)
        pivot = pivot.reindex(index=sorted(pivot.index, reverse=True))
        sns.heatmap(
            pivot,
            ax=ax,
            annot=True,
            fmt=".4f",
            cmap="viridis",
            linewidths=0.5,
            linecolor="grey",
        )
        ax.set_title(title)
        ax.set_xlabel(r"$g$")
        ax.set_ylabel(r"$\rho$")

    fig.suptitle("Leverage sweep: stationary moments of V = exp(Y)", fontsize=13)
    fig.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp11_figure.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"\nFigure saved to {fig_path}")


if __name__ == "__main__":
    main()
