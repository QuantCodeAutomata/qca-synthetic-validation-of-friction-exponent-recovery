"""Experiment 13: Zumbach time-irreversibility test on FI-2010 high-frequency data.

Procedure
---------
1. Load FI-2010 LOB data (or synthetic substitute with N=217 404 events).
2. Construct high-frequency return series r_t and variance proxy σ²_t.
3. Compute asymmetry A(τ) for τ=1..10.
4. Compute aggregate Zumbach statistic Z_agg = Σ A(τ).
5. Generate 2000 time-reversed surrogates.
6. Report observed statistic, 95th percentile, and p-value.

Results: results/exp13_results.csv, results/exp13_figure.png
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

from src.fi2010_loader import prepare_fi2010_model_inputs, generate_synthetic_fi2010_substitute
from src.zumbach_analysis import (
    compute_zumbach_asymmetry,
    aggregate_zumbach_statistic,
    time_reversed_surrogate_test,
)

DATA_FILE = os.path.join(os.path.dirname(__file__), "..", "data",
                         "Train_Dst_NoAuction_ZScore_CF_1.txt")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TAU_MAX = 10
N_SURROGATES = 2000
N_EVENTS = 217_404   # paper uses full dataset; synthetic fallback mirrors this
SEED = 42

os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp13():
    print("=" * 60)
    print("Experiment 13: Zumbach time-irreversibility (FI-2010)")
    print("=" * 60)

    # ---- Data loading -----------------------------------------------------
    synthetic = False
    if os.path.exists(DATA_FILE):
        xi, Y = prepare_fi2010_model_inputs(DATA_FILE, N=N_EVENTS)
        print(f"  Loaded FI-2010 data: {len(xi)} aligned events.")
    else:
        warnings.warn(
            "FI-2010 not found. Generating synthetic substitute "
            f"(N={N_EVENTS}). "
            "All results are for demonstration only.",
            UserWarning,
        )
        synthetic = True
        xi, Y = generate_synthetic_fi2010_substitute(N=N_EVENTS, seed=SEED)
        print(f"  Synthetic substitute: N={len(xi)}")

    ret = xi       # OFI ≈ return proxy
    var = Y**2     # squared signal ≈ variance proxy (all non-negative)

    # ---- Zumbach asymmetry ------------------------------------------------
    A = compute_zumbach_asymmetry(ret, var, tau_max=TAU_MAX)
    Z_obs = aggregate_zumbach_statistic(A)

    print(f"\n  A(tau) = {A}")
    print(f"  Z_agg (observed) = {Z_obs:.6f}")

    # ---- Surrogate test ---------------------------------------------------
    print(f"\n  Running {N_SURROGATES} time-reversed surrogates...")
    obs_stat, surr_array, p_val, crit_95 = time_reversed_surrogate_test(
        ret, var,
        tau_max=TAU_MAX,
        n_surrogates=N_SURROGATES,
        seed=SEED,
    )
    print(f"\n  Observed Z_agg : {obs_stat:.6f}")
    print(f"  95th |Z| pctile: {crit_95:.6f}")
    print(f"  p-value        : {p_val:.4f}")
    if synthetic:
        print("\n  ** NOTE: synthetic data used. **")

    # ---- Save results -----------------------------------------------------
    df_A = pd.DataFrame({"tau": np.arange(1, TAU_MAX + 1), "A_tau": A})
    df_summary = pd.DataFrame({
        "stat": ["Z_agg_observed", "crit_95", "p_value"],
        "value": [obs_stat, crit_95, p_val],
    })
    out_csv = os.path.join(RESULTS_DIR, "exp13_results.csv")
    pd.concat([df_summary,
               df_A.rename(columns={"tau": "stat", "A_tau": "value"}).assign(
                   stat=lambda df: "A(" + df["stat"].astype(str) + ")")
               ]).to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")

    # ---- Figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Left: A(tau) bar plot
    ax = axes[0]
    tau_arr = np.arange(1, TAU_MAX + 1)
    ax.bar(tau_arr, A, color="steelblue", alpha=0.75)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel(r"Lag $\tau$")
    ax.set_ylabel(r"$A(\tau)$")
    ax.set_title("Zumbach asymmetry A(τ)")

    # Right: surrogate distribution
    ax2 = axes[1]
    ax2.hist(np.abs(surr_array), bins=50, density=True,
             color="lightgray", label="|Surrogate Z|")
    ax2.axvline(abs(obs_stat), color="red", linewidth=1.5,
                label=f"|Observed|={abs(obs_stat):.4f}")
    ax2.axvline(crit_95, color="orange", linestyle="--",
                label=f"95th pctile={crit_95:.4f}")
    ax2.set_xlabel("|Z_agg|")
    ax2.set_ylabel("Density")
    ax2.set_title(f"Time-reversal surrogate test (p={p_val:.3f})")
    ax2.legend(fontsize=8)

    fig.suptitle("Exp 13 – Zumbach effect (FI-2010)" +
                 (" [SYNTHETIC]" if synthetic else ""), fontsize=10)
    fig.tight_layout()
    out_fig = os.path.join(RESULTS_DIR, "exp13_figure.png")
    fig.savefig(out_fig, dpi=100)
    plt.close(fig)
    print(f"Figure saved to {out_fig}")

    return df_summary


if __name__ == "__main__":
    run_exp13()
