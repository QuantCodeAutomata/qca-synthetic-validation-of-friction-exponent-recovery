"""
Experiment 10 – Quartic-potential sweep over cubic asymmetry c3.

For fixed a=1, d=1, sigma=1 and c3 ∈ {0, -0.5, -1.0, -1.5, -2.0},
computes:
  - Partition function Z
  - Stationary moments of V = exp(Y): mean, variance, skewness
  - Bistability condition c3^2 > 16*a*d

Outputs
-------
results/exp10_results.csv   – Table 2 analogue
results/exp10_figure.png    – stationary densities of Y for each c3
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import integrate

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.potential_analysis import (
    check_bistability,
    moment_sweep_table,
    quartic_potential,
    stationary_density,
    stationary_moments_V,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def main() -> None:
    print("=" * 65)
    print("Experiment 10: Quartic-potential sweep")
    print("=" * 65)

    a = 1.0
    d = 1.0
    sigma = 1.0
    c3_values = [0.0, -0.5, -1.0, -1.5, -2.0]

    print(f"  a        = {a}")
    print(f"  d        = {d}")
    print(f"  sigma    = {sigma}")
    print(f"  c3 grid  = {c3_values}")
    print()

    # ------------------------------------------------------------------
    # Compute moments table
    # ------------------------------------------------------------------
    df = moment_sweep_table(a=a, d=d, sigma=sigma, c3_values=c3_values)

    # Add Z and bistability
    Z_vals, is_bistable, crit_excess = [], [], []
    for c3 in c3_values:
        Z, _ = stationary_density(np.array([0.0]), a, c3, d, sigma)
        Z_vals.append(Z)
        bs = check_bistability(a, c3, d)
        is_bistable.append(bs["is_bistable"])
        crit_excess.append(bs["crit_sq_excess"])

    df["Z"] = Z_vals
    df["bistable"] = is_bistable
    df["crit_sq_excess"] = crit_excess

    col_order = ["c3", "Z", "mean_V", "var_V", "skew_V", "EV1", "EV2", "EV3", "bistable", "crit_sq_excess"]
    df = df[col_order]

    csv_path = os.path.join(RESULTS_DIR, "exp10_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")

    # Print Table 2 analogue
    print("\nTable 2 analogue (a=1, d=1, sigma=1):")
    print(df[["c3", "Z", "mean_V", "var_V", "skew_V", "bistable"]].to_string(index=False))

    # ------------------------------------------------------------------
    # Figure: stationary densities of Y
    # ------------------------------------------------------------------
    sns.set_theme(style="whitegrid", font_scale=1.1)
    fig, ax = plt.subplots(figsize=(8, 5))
    y_grid = np.linspace(-4, 4, 800)
    palette = sns.color_palette("viridis", len(c3_values))

    for idx, c3 in enumerate(c3_values):
        _, p = stationary_density(y_grid, a, c3, d, sigma)
        ax.plot(y_grid, p, label=rf"$c_3={c3}$", color=palette[idx])

    ax.set_xlabel(r"$y$")
    ax.set_ylabel(r"$p(y)$")
    ax.set_title(r"Stationary density of $Y$ for $a=1,\ d=1,\ \sigma=1$")
    ax.legend(title=r"$c_3$")

    fig.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp10_figure.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"\nFigure saved to {fig_path}")


if __name__ == "__main__":
    main()
