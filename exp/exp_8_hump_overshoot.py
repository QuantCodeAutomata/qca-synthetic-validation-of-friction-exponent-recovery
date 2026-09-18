"""Experiment 8: Posterior analysis of hump/overshoot in the kernel.

Informative priors are chosen so that β0 < β_inf (reversing the typical
ordering), which would imply an overshoot: the kernel first rises above its
initial value before decaying.

Prior
-----
  β0  ~ Beta(mean=0.30, SD=0.08)   → shapes on the *left* of (0,1)
  β_inf ~ Beta(mean=0.75, SD=0.10) → slower decay, larger β

From 30 000 posterior draws (documented reduced to 2 000 + 1 000 tune for
speed) the overshoot statistic is computed:

    O = max_{t>1} [G(t) - G(1)] / G(1)

Results: results/exp8_results.csv, results/exp8_figure.png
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
from src.bayesian_kernel import fit_bayesian_kernel_pymc, kernel_function, _beta_params_from_mean_sd

DATA_FILE = os.path.join(os.path.dirname(__file__), "..", "data",
                         "Train_Dst_NoAuction_ZScore_CF_1.txt")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
N = 15_000
L = 100
# Paper: 30 000 samples.  For speed we use 2 000 draws + 1 000 tune.
CHAINS = 2
DRAWS = 1_000
TUNE = 500
SEED = 42
LAG_GRID = np.arange(1, 201, dtype=np.float64)   # t = 1..200

os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Custom prior spec: β0 low, β_inf high
# ---------------------------------------------------------------------------

def fit_hump_prior(xi, Y):
    """Fit with β0 centred at 0.30 SD=0.08, β_inf centred at 0.75 SD=0.10."""
    import pymc as pm
    import pytensor.tensor as pt
    from src.bayesian_kernel import build_lag_matrix

    xi = np.asarray(xi, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    Phi = build_lag_matrix(xi, L)
    Y_obs_arr = Y[L:].copy()
    t_arr = np.arange(1, L + 1, dtype=np.float64)

    a0, b0 = _beta_params_from_mean_sd(0.30, 0.08)
    ai, bi = _beta_params_from_mean_sd(0.75, 0.10)

    with pm.Model():
        beta0 = pm.Beta("beta0", alpha=a0, beta=b0)
        beta_inf = pm.Beta("beta_inf", alpha=ai, beta=bi)
        c0 = pm.HalfNormal("c0", sigma=5.0)
        c_inf = pm.HalfNormal("c_inf", sigma=5.0)
        mu = pm.HalfNormal("mu", sigma=0.5)
        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)

        t_tensor = pt.as_tensor_variable(t_arr)
        Phi_tensor = pt.as_tensor_variable(Phi)

        g0 = c0 * pt.pow(t_tensor, beta0 - 1.0) * pt.exp(-mu * t_tensor)
        g_inf = c_inf * pt.pow(t_tensor, beta_inf - 1.0)
        mu_Y = pt.dot(Phi_tensor, g0 + g_inf)

        _ = pm.Normal("Y_obs", mu=mu_Y, sigma=sigma_eps, observed=Y_obs_arr)

        trace = pm.sample(
            draws=DRAWS,
            tune=TUNE,
            chains=CHAINS,
            target_accept=0.9,
            random_seed=SEED,
            progressbar=False,
            return_inferencedata=True,
        )
    return trace


# ---------------------------------------------------------------------------
# Overshoot statistic
# ---------------------------------------------------------------------------

def compute_overshoot(trace) -> np.ndarray:
    """Compute O = max_{t>1}[G(t)-G(1)]/G(1) for each posterior draw."""
    b0_all = trace.posterior["beta0"].values.flatten()
    bi_all = trace.posterior["beta_inf"].values.flatten()
    c0_all = trace.posterior["c0"].values.flatten()
    ci_all = trace.posterior["c_inf"].values.flatten()
    mu_all = trace.posterior["mu"].values.flatten()

    n_draws = len(b0_all)
    O = np.empty(n_draws)

    for i in range(n_draws):
        g = kernel_function(LAG_GRID, b0_all[i], bi_all[i], mu_all[i], c0_all[i], ci_all[i])
        g1 = g[0]
        if g1 <= 0:
            O[i] = np.nan
        else:
            O[i] = (g[1:].max() - g1) / g1

    return O


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp8():
    print("=" * 60)
    print("Experiment 8: Hump / overshoot in kernel posterior")
    print("=" * 60)

    # Data
    synthetic = False
    if os.path.exists(DATA_FILE):
        xi, Y = prepare_fi2010_model_inputs(DATA_FILE, N=N)
    else:
        warnings.warn("FI-2010 not found – using synthetic substitute.", UserWarning)
        synthetic = True
        xi, Y = generate_synthetic_fi2010_substitute(N=N, seed=SEED)
    print(f"  N={len(xi)}, L={L}, chains={CHAINS}, draws={DRAWS}+{TUNE} tune")
    print("  Priors: β0~Beta(mean=0.30,SD=0.08), β_inf~Beta(mean=0.75,SD=0.10)")
    print("  [Production: 30 000 draws recommended]")

    print("\nFitting model with 'hump' priors...")
    trace = fit_hump_prior(xi, Y)

    print("Computing overshoot statistic...")
    O = compute_overshoot(trace)
    O_valid = O[np.isfinite(O)]

    O_mean = float(O_valid.mean())
    O_hdi = az.hdi(O_valid, hdi_prob=0.95)
    P_positive = float(np.mean(O_valid > 0))

    print(f"\n  Overshoot O:")
    print(f"    Posterior mean : {O_mean:.4f}")
    print(f"    95% CI         : [{O_hdi[0]:.4f}, {O_hdi[1]:.4f}]")
    print(f"    P(O > 0)       : {P_positive:.4f}")
    if synthetic:
        print("\n  ** NOTE: synthetic data used. **")

    # Save results
    df_res = pd.DataFrame({
        "stat": ["O_mean", "O_hdi_lo", "O_hdi_hi", "P_O_positive", "divergences"],
        "value": [O_mean, float(O_hdi[0]), float(O_hdi[1]), P_positive,
                  int(trace.sample_stats["diverging"].values.sum())],
    })
    out_csv = os.path.join(RESULTS_DIR, "exp8_results.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")

    # Figure: distribution of O
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(O_valid, bins=60, density=True, color="steelblue", alpha=0.7)
    ax.axvline(0, color="black", linestyle="--", linewidth=0.9, label="O=0")
    ax.axvline(O_mean, color="red", linestyle="-", linewidth=1.2,
               label=f"mean={O_mean:.3f}")
    ax.set_xlabel("Overshoot O")
    ax.set_ylabel("Posterior density")
    ax.set_title("Exp 8 – Distribution of kernel overshoot O")
    ax.legend()
    fig.tight_layout()
    out_fig = os.path.join(RESULTS_DIR, "exp8_figure.png")
    fig.savefig(out_fig, dpi=100)
    plt.close(fig)
    print(f"Figure saved to {out_fig}")

    return df_res


if __name__ == "__main__":
    run_exp8()
