"""Experiment 7: Cross-dataset robustness check for the Bayesian kernel model.

Three auxiliary datasets are used to test whether the two-exponent kernel
structure is data-specific or generic:

  1. EUR/USD FX daily log-returns + rolling realised variance (yfinance: 'EURUSD=X')
  2. BTC/USD daily log-returns + rolling realised variance  (yfinance: 'BTC-USD')
  3. SPY 5-minute intraday bars – log-returns + rolling realised variance

For each dataset the model is fit with L=50 (smaller for speed) and
admissible priors.  The expected outcome on unrelated or i.i.d.-like data is
shrinkage ≈ 1 (posterior ≈ prior, no identification).

If any download fails, a synthetic substitute is used and documented.

Results: results/exp7_results.csv
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.spy_loader import load_spy_daily, compute_log_returns, compute_garman_klass_variance
from src.bayesian_kernel import fit_bayesian_kernel_pymc
from src.fi2010_loader import generate_synthetic_fi2010_substitute

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
L = 50
CHAINS = 2
DRAWS = 1_000
TUNE = 500
SEED = 42
RV_WINDOW = 20   # rolling window for daily data (≈ 1 month)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Data builders
# ---------------------------------------------------------------------------

def _rolling_rv(returns: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(returns)
    return s.rolling(window, min_periods=window).var().values


def _build_dataset_daily(ticker: str, start: str, end: str, window: int = RV_WINDOW,
                         seed_fallback: int = 0) -> tuple[np.ndarray, np.ndarray, bool]:
    synthetic = False
    try:
        df = load_spy_daily(start=start, end=end, ticker=ticker)
        if df.empty or len(df) < window + L + 10:
            raise ValueError("Insufficient data.")
        ret = compute_log_returns(df["close"]).values.astype(np.float64)
        rv = _rolling_rv(ret, window)
        valid = np.isfinite(ret) & np.isfinite(rv)
        xi, Y = ret[valid], rv[valid]
    except Exception as exc:
        warnings.warn(
            f"Could not load {ticker}: {exc}. Using synthetic substitute.",
            UserWarning,
        )
        synthetic = True
        xi, Y = generate_synthetic_fi2010_substitute(N=3000, seed=seed_fallback)
    return xi, Y, synthetic


def _build_spy_intraday(start: str, end: str, freq: str = "5min",
                        window: int = 50, seed_fallback: int = 10) -> tuple[np.ndarray, np.ndarray, bool]:
    synthetic = False
    try:
        from src.spy_loader import load_spy_intraday
        df = load_spy_intraday(start=start, end=end, freq=freq)
        if df.empty or len(df) < window + L + 10:
            raise ValueError("Insufficient intraday data.")
        ret = compute_log_returns(df["close"]).values.astype(np.float64)
        rv = _rolling_rv(ret, window)
        valid = np.isfinite(ret) & np.isfinite(rv)
        xi, Y = ret[valid], rv[valid]
    except Exception as exc:
        warnings.warn(
            f"SPY intraday load failed: {exc}. Using synthetic substitute.",
            UserWarning,
        )
        synthetic = True
        xi, Y = generate_synthetic_fi2010_substitute(N=5000, seed=seed_fallback)
    return xi, Y, synthetic


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp7():
    print("=" * 60)
    print("Experiment 7: Cross-dataset robustness")
    print("=" * 60)

    datasets = [
        ("EUR/USD daily",  None, "eurusd"),
        ("BTC/USD daily",  None, "btcusd"),
        ("SPY 5-min intraday", None, "spy_intra"),
    ]

    # Build data
    xi_eurusd, Y_eurusd, syn_eu = _build_dataset_daily(
        "EURUSD=X", "2010-01-01", "2024-12-31", seed_fallback=1)
    xi_btc,    Y_btc,    syn_bt = _build_dataset_daily(
        "BTC-USD",  "2017-01-01", "2024-12-31", seed_fallback=2)
    xi_spy,    Y_spy,    syn_sp = _build_spy_intraday(
        "2024-01-02", "2024-03-31", freq="5min", seed_fallback=3)

    data_items = [
        ("EUR/USD daily", xi_eurusd, Y_eurusd, syn_eu),
        ("BTC/USD daily", xi_btc,    Y_btc,    syn_bt),
        ("SPY 5-min",     xi_spy,    Y_spy,    syn_sp),
    ]

    rows = []
    for name, xi, Y, is_synthetic in data_items:
        print(f"\n  Dataset: {name}  (N={len(xi)}, synthetic={is_synthetic})")
        try:
            res = fit_bayesian_kernel_pymc(
                Y=Y, xi=xi, L=L,
                prior_spec="admissible",
                n_samples=DRAWS,
                n_tune=TUNE,
                target_accept=0.9,
                seed=SEED,
                chains=CHAINS,
                progressbar=False,
            )
            ps = res["posterior_stats"]
            sh = res["shrinkage"]
            row = {
                "dataset": name,
                "synthetic": is_synthetic,
                "N": len(xi),
                "beta0_mean": ps["beta0"]["mean"],
                "beta0_sd": ps["beta0"]["sd"],
                "beta0_shrinkage": sh["beta0"],
                "beta_inf_mean": ps["beta_inf"]["mean"],
                "beta_inf_sd": ps["beta_inf"]["sd"],
                "beta_inf_shrinkage": sh["beta_inf"],
                "divergences": res["divergences"],
            }
        except Exception as exc:
            warnings.warn(f"Fit failed for {name}: {exc}", UserWarning)
            row = {
                "dataset": name, "synthetic": is_synthetic, "N": len(xi),
                "beta0_mean": np.nan, "beta0_sd": np.nan, "beta0_shrinkage": np.nan,
                "beta_inf_mean": np.nan, "beta_inf_sd": np.nan, "beta_inf_shrinkage": np.nan,
                "divergences": np.nan,
            }
        rows.append(row)
        print(f"    β0: mean={row['beta0_mean']:.4f}  shrinkage={row['beta0_shrinkage']:.3f}")
        print(f"    β∞: mean={row['beta_inf_mean']:.4f}  shrinkage={row['beta_inf_shrinkage']:.3f}")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "exp7_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nCross-dataset table saved to {out_csv}")
    print(df[["dataset", "N", "beta0_mean", "beta0_shrinkage",
              "beta_inf_mean", "beta_inf_shrinkage"]].to_string(index=False))

    return df


if __name__ == "__main__":
    run_exp7()
