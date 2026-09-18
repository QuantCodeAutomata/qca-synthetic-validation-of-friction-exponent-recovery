"""Experiment 4: Bayesian two-exponent kernel model on FI-2010 LOB data.

Reproducibility log
-------------------
* Dataset  : FI-2010 (Train_Dst_NoAuction_ZScore_CF_1.txt).  If absent, a
             synthetic substitute is generated and this is documented below.
* Model    : G(t) = c0*t^(β0-1)*exp(-μ*t) + c_inf*t^(βinf-1)
* Priors   : admissible (Beta(5.83,2.50) for betas, HalfNormal for amplitudes)
* Sampler  : NUTS (PyMC 5), target_accept=0.9, 2 chains
* Draws    : 1000 draws + 500 tune per chain  [production: 2000+1000]
* Seed     : 42
* Results  : results/exp4_results.csv, results/exp4_trace.png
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
from src.bayesian_kernel import fit_bayesian_kernel_pymc, kernel_function

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_FILE = os.path.join(os.path.dirname(__file__), "..", "data",
                         "Train_Dst_NoAuction_ZScore_CF_1.txt")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
N = 15_000
L = 100
CHAINS = 2
DRAWS = 1_000    # set to 2000 for production
TUNE = 500       # set to 1000 for production
SEED = 42
SYNTHETIC_USED = False

os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data():
    global SYNTHETIC_USED
    if os.path.exists(DATA_FILE):
        print(f"Loading FI-2010 data from {DATA_FILE}")
        xi, Y = prepare_fi2010_model_inputs(DATA_FILE, N=N)
        print(f"  Loaded {len(xi)} aligned observations.")
    else:
        warnings.warn(
            "FI-2010 file not found. Using synthetic substitute. "
            "All results are for testing/demonstration only.",
            UserWarning,
        )
        SYNTHETIC_USED = True
        xi, Y = generate_synthetic_fi2010_substitute(N=N, seed=SEED)
        print("Using synthetic substitute (N={}).".format(N))
    return xi, Y


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp4():
    print("=" * 60)
    print("Experiment 4: Bayesian kernel model (admissible priors)")
    print("=" * 60)

    xi, Y = load_data()
    T = len(xi)
    print(f"  T={T}, L={L}, chains={CHAINS}, draws={DRAWS}, tune={TUNE}")

    # Fit model
    print("\nFitting Bayesian model...")
    result = fit_bayesian_kernel_pymc(
        Y=Y, xi=xi, L=L,
        prior_spec="admissible",
        n_samples=DRAWS,
        n_tune=TUNE,
        target_accept=0.9,
        seed=SEED,
        chains=CHAINS,
        progressbar=False,
    )

    trace = result["trace"]
    ps = result["posterior_stats"]
    shrinkage = result["shrinkage"]
    divergences = result["divergences"]
    ess = result["ESS"]
    rhat = result["Rhat"]

    # Derived quantities
    beta0_draws = trace.posterior["beta0"].values.flatten()
    beta_inf_draws = trace.posterior["beta_inf"].values.flatten()

    H0 = beta0_draws - 0.5                 # tests beta0 > 0.5
    delta_beta = beta0_draws - beta_inf_draws

    hdi_delta_beta = az.hdi(delta_beta, hdi_prob=0.95)
    delta_beta_mean = float(delta_beta.mean())
    delta_beta_excludes_zero = not (hdi_delta_beta[0] <= 0 <= hdi_delta_beta[1])

    print("\n--- Posterior Summary ---")
    params = ["beta0", "beta_inf", "c0", "c_inf", "mu", "sigma_eps"]
    rows = []
    for p in params:
        row = {
            "param": p,
            "mean": ps[p]["mean"],
            "sd": ps[p]["sd"],
            "hdi89_lo": ps[p]["hdi89"][0],
            "hdi89_hi": ps[p]["hdi89"][1],
            "eti89_lo": ps[p]["eti89"][0],
            "eti89_hi": ps[p]["eti89"][1],
            "shrinkage": shrinkage[p],
            "ESS": ess[p],
            "Rhat": rhat[p],
        }
        rows.append(row)
        print(f"  {p:12s}: mean={row['mean']:.4f}  sd={row['sd']:.4f}  "
              f"shrinkage={row['shrinkage']:.3f}  "
              f"ESS={row['ESS']:.0f}  Rhat={row['Rhat']:.4f}")

    print(f"\n  Δβ = β0 - β_inf: mean={delta_beta_mean:.4f}  "
          f"95% HDI=[{hdi_delta_beta[0]:.4f}, {hdi_delta_beta[1]:.4f}]  "
          f"excludes zero: {delta_beta_excludes_zero}")
    print(f"  H0 (β0-0.5): mean={float(H0.mean()):.4f}")
    print(f"  Divergences: {divergences}")

    if SYNTHETIC_USED:
        print("\n  ** NOTE: results are based on synthetic data, not FI-2010. **")

    # Save table
    df_res = pd.DataFrame(rows)
    df_res.loc[len(df_res)] = {
        "param": "Delta_beta",
        "mean": delta_beta_mean,
        "sd": float(delta_beta.std()),
        "hdi89_lo": float(az.hdi(delta_beta, 0.89)[0]),
        "hdi89_hi": float(az.hdi(delta_beta, 0.89)[1]),
        "eti89_lo": float(np.percentile(delta_beta, 5.5)),
        "eti89_hi": float(np.percentile(delta_beta, 94.5)),
        "shrinkage": np.nan,
        "ESS": np.nan,
        "Rhat": np.nan,
    }
    out_csv = os.path.join(RESULTS_DIR, "exp4_results.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")

    # Trace plot
    fig, axes = plt.subplots(len(params), 2, figsize=(12, 2 * len(params)))
    for i, p in enumerate(params):
        draws_arr = trace.posterior[p].values
        # Trace
        for ch in range(draws_arr.shape[0]):
            axes[i, 0].plot(draws_arr[ch], alpha=0.6, linewidth=0.5)
        axes[i, 0].set_ylabel(p)
        axes[i, 0].set_xlabel("Draw")
        # Density
        all_draws = draws_arr.flatten()
        axes[i, 1].hist(all_draws, bins=40, density=True, color="steelblue", alpha=0.7)
        axes[i, 1].set_xlabel(p)
        axes[i, 1].set_ylabel("Density")
    fig.suptitle("Exp 4 – Posterior traces (admissible priors)", fontsize=10)
    fig.tight_layout()
    out_fig = os.path.join(RESULTS_DIR, "exp4_trace.png")
    fig.savefig(out_fig, dpi=100)
    plt.close(fig)
    print(f"Trace plot saved to {out_fig}")

    return result, df_res


if __name__ == "__main__":
    run_exp4()
