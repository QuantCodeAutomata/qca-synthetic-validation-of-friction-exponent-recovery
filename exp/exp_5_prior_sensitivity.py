"""Experiment 5: Prior-sensitivity analysis for the Bayesian kernel model.

Three prior specifications are compared on the same dataset:
  A – admissible:    Beta(5.83, 2.50) for β0, β_inf
  B – informative:   β0 centred at 0.70 (SD=0.08), β_inf centred at 0.25 (SD=0.10)
  C – uniform:       Uniform(0.01, 0.99) for β0, β_inf

For each fit we report posterior means, SDs, shrinkage, H0 = E[β0-0.5],
and whether the 95 % HDI of Δβ = β0 − β_inf excludes zero.

Results: results/exp5_results.csv, results/exp5_figure.png
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import arviz as az

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.fi2010_loader import prepare_fi2010_model_inputs, generate_synthetic_fi2010_substitute
from src.bayesian_kernel import fit_bayesian_kernel_pymc

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_FILE = os.path.join(os.path.dirname(__file__), "..", "data",
                         "Train_Dst_NoAuction_ZScore_CF_1.txt")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
N = 15_000
L = 100
CHAINS = 2
DRAWS = 1_000
TUNE = 500
SEED = 42

os.makedirs(RESULTS_DIR, exist_ok=True)


def load_data():
    if os.path.exists(DATA_FILE):
        xi, Y = prepare_fi2010_model_inputs(DATA_FILE, N=N)
    else:
        warnings.warn(
            "FI-2010 not found – using synthetic substitute.", UserWarning
        )
        xi, Y = generate_synthetic_fi2010_substitute(N=N, seed=SEED)
    return xi, Y


def summarise_fit(result, label: str) -> dict:
    """Extract key statistics from a fit result dict."""
    trace = result["trace"]
    ps = result["posterior_stats"]
    shrinkage = result["shrinkage"]

    beta0_d = trace.posterior["beta0"].values.flatten()
    beta_inf_d = trace.posterior["beta_inf"].values.flatten()
    delta = beta0_d - beta_inf_d
    hdi95 = az.hdi(delta, hdi_prob=0.95)

    row = {"fit": label}
    for p in ["beta0", "beta_inf", "c0", "c_inf", "mu"]:
        row[f"{p}_mean"] = ps[p]["mean"]
        row[f"{p}_sd"] = ps[p]["sd"]
        row[f"{p}_shrinkage"] = shrinkage.get(p, np.nan)
    row["H0_mean"] = float((beta0_d - 0.5).mean())
    row["delta_beta_mean"] = float(delta.mean())
    row["delta_beta_hdi95_lo"] = float(hdi95[0])
    row["delta_beta_hdi95_hi"] = float(hdi95[1])
    row["delta_excludes_zero"] = not (hdi95[0] <= 0 <= hdi95[1])
    row["divergences"] = result["divergences"]
    return row


def run_exp5():
    print("=" * 60)
    print("Experiment 5: Prior-sensitivity analysis")
    print("=" * 60)

    xi, Y = load_data()
    print(f"  Data: {len(xi)} observations,  L={L}")

    fit_specs = [
        ("admissible",      "A – admissible"),
        ("informative_b0high", "B – informative (β0 high)"),
        ("uniform",         "C – uniform"),
    ]

    results = {}
    draws_dict = {}   # store posterior draws for plotting

    for spec_key, label in fit_specs:
        print(f"\nFitting {label} ...")
        res = fit_bayesian_kernel_pymc(
            Y=Y, xi=xi, L=L,
            prior_spec=spec_key,
            n_samples=DRAWS,
            n_tune=TUNE,
            target_accept=0.9,
            seed=SEED,
            chains=CHAINS,
            progressbar=False,
        )
        results[spec_key] = res
        b0 = res["trace"].posterior["beta0"].values.flatten()
        bi = res["trace"].posterior["beta_inf"].values.flatten()
        draws_dict[label] = b0 - bi
        print(f"  Divergences: {res['divergences']}")

    # Build summary table
    rows = []
    for spec_key, label in fit_specs:
        rows.append(summarise_fit(results[spec_key], label))

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "exp5_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nResults table saved to {out_csv}")
    print(df[["fit", "beta0_mean", "beta_inf_mean", "delta_beta_mean",
              "delta_beta_hdi95_lo", "delta_beta_hdi95_hi",
              "delta_excludes_zero"]].to_string(index=False))

    # Plot densities of Δβ
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["steelblue", "darkorange", "green"]
    for (label, draws), color in zip(draws_dict.items(), colors):
        ax.hist(draws, bins=60, density=True, alpha=0.45, label=label, color=color)
    ax.axvline(0, color="black", linestyle="--", linewidth=0.9, label="0")
    ax.set_xlabel(r"$\Delta\beta = \beta_0 - \beta_\infty$")
    ax.set_ylabel("Posterior density")
    ax.set_title("Exp 5 – Prior sensitivity: posterior of Δβ")
    ax.legend()
    fig.tight_layout()
    out_fig = os.path.join(RESULTS_DIR, "exp5_figure.png")
    fig.savefig(out_fig, dpi=100)
    plt.close(fig)
    print(f"Figure saved to {out_fig}")

    return df


if __name__ == "__main__":
    run_exp5()
