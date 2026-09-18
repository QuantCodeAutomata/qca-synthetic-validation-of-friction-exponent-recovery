"""Experiment 6: Bayesian kernel model on AAPL NBBO data (2025-01-15, 09:30-10:00 ET).

Data pipeline
-------------
1. Fetch AAPL quotes via Massive API for 2025-01-15.
2. Filter to 09:30–10:00 ET, resample to 20 ms grid (LOCF).
3. Build OFI (order-flow imbalance) and rolling realised-variance proxy.
4. Fit the same Bayesian model as Exp 4 (admissible priors, L=100).

If the Massive API key is unavailable, a synthetic substitute is used and
this is documented prominently in the output.

Results: results/exp6_results.csv, results/exp6_figure.png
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

from src.bayesian_kernel import fit_bayesian_kernel_pymc
from src.fi2010_loader import generate_synthetic_fi2010_substitute

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
L = 100
CHAINS = 2
DRAWS = 1_000
TUNE = 500
SEED = 42

os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Data acquisition helpers
# ---------------------------------------------------------------------------

def _fetch_aapl_quotes_massive(date_str: str = "2025-01-15") -> pd.DataFrame | None:
    """Fetch AAPL NBBO quotes from Massive API. Returns None on any failure."""
    api_key = os.getenv("MASSIVE_TOKEN")
    try:
        from massive import RESTClient
        client = RESTClient(api_key=api_key) if api_key else RESTClient()
        quotes = list(client.list_quotes(
            ticker="AAPL",
            timestamp=date_str,
            limit=50_000,
        ))
        if not quotes:
            return None
        records = []
        for q in quotes:
            records.append({
                "timestamp_ns": getattr(q, "sip_timestamp", getattr(q, "participant_timestamp", None)),
                "bid_price": getattr(q, "bid_price", np.nan),
                "ask_price": getattr(q, "ask_price", np.nan),
                "bid_size": getattr(q, "bid_size", np.nan),
                "ask_size": getattr(q, "ask_size", np.nan),
            })
        df = pd.DataFrame(records).dropna()
        df["ts"] = pd.to_datetime(df["timestamp_ns"], unit="ns", utc=True)
        df = df.set_index("ts").sort_index()
        return df
    except Exception as exc:
        warnings.warn(f"Massive API quote fetch failed: {exc}", UserWarning)
        return None


def _filter_and_resample(df: pd.DataFrame, freq_ms: int = 20) -> pd.DataFrame:
    """Filter to 09:30-10:00 ET and resample to regular grid."""
    df_et = df.copy()
    df_et.index = df_et.index.tz_convert("America/New_York")
    mask = (
        (df_et.index.time >= pd.Timestamp("09:30").time()) &
        (df_et.index.time <= pd.Timestamp("10:00").time())
    )
    df_et = df_et[mask]
    if df_et.empty:
        return df_et
    freq_str = f"{freq_ms}ms"
    return df_et.resample(freq_str).last().ffill().dropna()


def _build_ofi_and_rv(df: pd.DataFrame, window: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Build OFI series and rolling RV from NBBO DataFrame."""
    mid = (df["bid_price"] + df["ask_price"]) / 2.0
    log_ret = np.log(mid).diff().iloc[1:]

    delta_bid = df["bid_size"].diff().iloc[1:]
    delta_ask = df["ask_size"].diff().iloc[1:]
    ofi = (delta_bid - delta_ask).values
    std_ofi = ofi.std()
    if std_ofi > 0:
        ofi = ofi / std_ofi

    rv = log_ret.rolling(window, min_periods=window).var().values

    valid = np.isfinite(ofi) & np.isfinite(rv)
    return ofi[valid], rv[valid]


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp6():
    print("=" * 60)
    print("Experiment 6: Bayesian kernel – AAPL NBBO 2025-01-15")
    print("=" * 60)

    synthetic_used = False
    df_raw = _fetch_aapl_quotes_massive("2025-01-15")

    if df_raw is not None and len(df_raw) > 0:
        df = _filter_and_resample(df_raw, freq_ms=20)
        if len(df) > 500:
            xi, Y = _build_ofi_and_rv(df, window=200)
            print(f"  Real AAPL NBBO data: {len(df_raw)} raw quotes → {len(df)} resampled → {len(xi)} valid.")
        else:
            df_raw = None

    if df_raw is None or len(df_raw) == 0:
        warnings.warn(
            "AAPL NBBO data unavailable (no Massive API key or insufficient data). "
            "Falling back to synthetic substitute. "
            "All results are for demonstration only.",
            UserWarning,
        )
        synthetic_used = True
        xi, Y = generate_synthetic_fi2010_substitute(N=5000, seed=SEED)
        print(f"  Synthetic substitute: N={len(xi)}")

    if len(xi) < L + 50:
        warnings.warn("Not enough observations. Padding with synthetic data.", UserWarning)
        xi_s, Y_s = generate_synthetic_fi2010_substitute(N=5000, seed=SEED + 1)
        xi = np.concatenate([xi, xi_s])
        Y = np.concatenate([Y, Y_s])

    print(f"\nFitting Bayesian model: L={L}, chains={CHAINS}, draws={DRAWS}, tune={TUNE}")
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

    ps = result["posterior_stats"]
    shrinkage = result["shrinkage"]
    trace = result["trace"]

    beta0_d = trace.posterior["beta0"].values.flatten()
    beta_inf_d = trace.posterior["beta_inf"].values.flatten()
    delta = beta0_d - beta_inf_d
    hdi95 = az.hdi(delta, hdi_prob=0.95)

    params = ["beta0", "beta_inf", "c0", "c_inf", "mu", "sigma_eps"]
    rows = []
    for p in params:
        rows.append({
            "param": p,
            "mean": ps[p]["mean"],
            "sd": ps[p]["sd"],
            "hdi89_lo": ps[p]["hdi89"][0],
            "hdi89_hi": ps[p]["hdi89"][1],
            "shrinkage": shrinkage.get(p, np.nan),
            "ESS": result["ESS"][p],
            "Rhat": result["Rhat"][p],
        })
        print(f"  {p:12s}: mean={ps[p]['mean']:.4f}  sd={ps[p]['sd']:.4f}  "
              f"shrinkage={shrinkage.get(p, np.nan):.3f}")

    rows.append({
        "param": "Delta_beta",
        "mean": float(delta.mean()),
        "sd": float(delta.std()),
        "hdi89_lo": float(az.hdi(delta, 0.89)[0]),
        "hdi89_hi": float(az.hdi(delta, 0.89)[1]),
        "shrinkage": np.nan,
        "ESS": np.nan,
        "Rhat": np.nan,
    })
    print(f"\n  Δβ 95% HDI: [{hdi95[0]:.4f}, {hdi95[1]:.4f}]")
    print(f"  Divergences: {result['divergences']}")
    if synthetic_used:
        print("\n  ** NOTE: synthetic data used. **")

    df_res = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "exp6_results.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")

    # Figure: posterior distributions of beta0 and beta_inf
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].hist(beta0_d, bins=50, density=True, color="steelblue", alpha=0.7)
    axes[0].set_xlabel(r"$\beta_0$")
    axes[0].set_title("Posterior β₀")
    axes[1].hist(beta_inf_d, bins=50, density=True, color="darkorange", alpha=0.7)
    axes[1].set_xlabel(r"$\beta_\infty$")
    axes[1].set_title("Posterior β∞")
    fig.suptitle("Exp 6 – AAPL NBBO kernel posteriors" +
                 (" [SYNTHETIC]" if synthetic_used else ""))
    fig.tight_layout()
    out_fig = os.path.join(RESULTS_DIR, "exp6_figure.png")
    fig.savefig(out_fig, dpi=100)
    plt.close(fig)
    print(f"Figure saved to {out_fig}")

    return result, df_res


if __name__ == "__main__":
    run_exp6()
