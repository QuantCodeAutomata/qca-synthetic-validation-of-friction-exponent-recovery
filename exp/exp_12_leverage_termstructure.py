"""Experiment 12: Leverage term-structure test on SPY daily data 2010-2024.

Procedure
---------
1. Load SPY daily OHLCV 2010-2024.
2. Compute daily log-returns r_t and Garman-Klass variance proxy σ²_t.
3. Compute leverage term structure C(τ) = corr(r_t, σ²_{t+τ}) for τ=0..20.
4. Compute aggregate statistic L = Σ_{τ=1}^{20} |C(τ)| / |C(0)|.
5. Generate 5000 block sign-resampling surrogates (block_size=5).
6. Report p-value and 95th-percentile critical value.

Results: results/exp12_results.csv, results/exp12_figure.png
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.spy_loader import load_spy_daily, compute_garman_klass_variance, compute_log_returns
from src.leverage_analysis import (
    compute_leverage_term_structure,
    leverage_term_structure_statistic,
    surrogate_leverage_test,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TAU_MAX = 20
N_SURROGATES = 5000
BLOCK_SIZE = 5
SEED = 42

os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp12():
    print("=" * 60)
    print("Experiment 12: Leverage term-structure (SPY 2010-2024)")
    print("=" * 60)

    # ---- Load data --------------------------------------------------------
    synthetic = False
    try:
        df = load_spy_daily(start="2010-01-01", end="2024-12-31", ticker="SPY")
        if df.empty:
            raise ValueError("Empty dataframe")
        ret = compute_log_returns(df["close"]).values.astype(np.float64)
        gk = compute_garman_klass_variance(df).values[1:].astype(np.float64)
        # Align: ret already drops first observation
        min_len = min(len(ret), len(gk))
        ret, gk = ret[:min_len], gk[:min_len]
        valid = np.isfinite(ret) & np.isfinite(gk)
        ret, gk = ret[valid], gk[valid]
        print(f"  Loaded {len(ret)} daily observations (2010-2024).")
    except Exception as exc:
        warnings.warn(f"SPY data load failed: {exc}. Using synthetic.", UserWarning)
        synthetic = True
        rng = np.random.default_rng(SEED)
        N = 3773
        # Synthetic data with mild leverage: negative returns → higher future vol
        ret = rng.normal(0, 0.01, N)
        gk = 0.01**2 + np.convolve(
            -ret, np.exp(-0.3 * np.arange(50)), mode="full"
        )[:N] * 1e-4
        gk = np.abs(gk)
        print(f"  Synthetic substitute: N={N}")

    # ---- Leverage term structure -------------------------------------------
    C = compute_leverage_term_structure(ret, gk, tau_max=TAU_MAX)
    observed_L = leverage_term_structure_statistic(C)

    print(f"\n  C(0)  = {C[0]:.6f}")
    print(f"  C(1)  = {C[1]:.6f}")
    print(f"  C(5)  = {C[min(5,TAU_MAX)]:.6f}")
    print(f"  L_obs = {observed_L:.6f}")

    # ---- Surrogate test ---------------------------------------------------
    print(f"\n  Running {N_SURROGATES} block sign-resampling surrogates "
          f"(block_size={BLOCK_SIZE})...")
    obs_L, surr_L, p_val, crit_95 = surrogate_leverage_test(
        ret, gk,
        tau_max=TAU_MAX,
        n_surrogates=N_SURROGATES,
        block_size=BLOCK_SIZE,
        seed=SEED,
    )

    print(f"\n  Observed L : {obs_L:.4f}")
    print(f"  95th pctile: {crit_95:.4f}")
    print(f"  p-value    : {p_val:.4f}")
    if synthetic:
        print("\n  ** NOTE: synthetic data used. **")

    # ---- Save results -----------------------------------------------------
    tau_vals = np.arange(TAU_MAX + 1)
    df_C = pd.DataFrame({"tau": tau_vals, "C_tau": C})
    df_summary = pd.DataFrame({
        "stat": ["observed_L", "critical_95", "p_value"],
        "value": [obs_L, crit_95, p_val],
    })
    out_csv = os.path.join(RESULTS_DIR, "exp12_results.csv")
    pd.concat([df_summary,
               df_C.rename(columns={"tau": "stat", "C_tau": "value"}).assign(
                   stat=lambda df: "C(" + df["stat"].astype(str) + ")")
               ]).to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")

    # ---- Figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Left: term structure
    ax = axes[0]
    ax.bar(tau_vals[1:], C[1:], color="steelblue", alpha=0.75)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel(r"Lag $\tau$")
    ax.set_ylabel(r"$C(\tau)$")
    ax.set_title("Leverage term structure C(τ)")

    # Right: surrogate distribution
    ax2 = axes[1]
    ax2.hist(surr_L, bins=50, density=True, color="lightgray", label="Surrogates")
    ax2.axvline(obs_L, color="red", linewidth=1.5, label=f"Observed L={obs_L:.3f}")
    ax2.axvline(crit_95, color="orange", linestyle="--",
                label=f"95th pctile={crit_95:.3f}")
    ax2.set_xlabel("Surrogate L statistic")
    ax2.set_ylabel("Density")
    ax2.set_title(f"Surrogate test (p={p_val:.3f})")
    ax2.legend(fontsize=8)

    fig.suptitle("Exp 12 – Leverage term structure (SPY 2010-2024)" +
                 (" [SYNTHETIC]" if synthetic else ""), fontsize=10)
    fig.tight_layout()
    out_fig = os.path.join(RESULTS_DIR, "exp12_figure.png")
    fig.savefig(out_fig, dpi=100)
    plt.close(fig)
    print(f"Figure saved to {out_fig}")

    return df_summary


if __name__ == "__main__":
    run_exp12()
