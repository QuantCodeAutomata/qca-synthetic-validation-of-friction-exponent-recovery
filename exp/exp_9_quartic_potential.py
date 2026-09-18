"""Experiment 9: Quartic potential analysis of volatility proxy distributions.

Datasets
--------
  1. SPY daily 2010-2024 (N ≈ 3773)
  2. SPY daily 2010-2026 (N ≈ 4154 or whatever is available)
  3. Top-20 S&P 500 pooled idiosyncratic variance (PCA residual) [documented gap]

For each dataset:
  a. Compute Garman-Klass daily variance proxy, standardise it.
  b. Fit quartic potential U(y) = a·y²/2 + c3·y³/6 + d·y⁴/4 by MLE.
  c. Check bistability: c3² > 16·a·d?
  d. Compute sample skewness with SE = sqrt(6/N).
  e. Plot fitted density vs empirical histogram.

Reproducibility gap: exact pooled equity requires downloading and
PCA-processing the full S&P 500 constituent history.  We approximate with
the top-20 SPDR sector ETFs available from yfinance.

Results: results/exp9_results.csv, results/exp9_figure.png
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import integrate, stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.spy_loader import load_spy_daily, compute_garman_klass_variance
from src.potential_analysis import (
    quartic_potential,
    fit_quartic_potential_mle,
    check_bistability,
    stationary_density,
    compute_sample_skewness,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Proxy for S&P 500 sub-universe (publicly available sector ETFs)
SECTOR_ETFS = ["XLK", "XLF", "XLV", "XLE", "XLI", "XLU", "XLY", "XLP",
               "XLB", "XLRE", "XLC", "VNQ", "GLD", "TLT", "LQD",
               "IWM", "EEM", "EFA", "VGK", "FXI"]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _load_spy_gk(start: str, end: str) -> np.ndarray:
    df = load_spy_daily(start=start, end=end, ticker="SPY")
    gk = compute_garman_klass_variance(df).values.astype(np.float64)
    gk = gk[np.isfinite(gk)]
    return gk


def _standardise(x: np.ndarray) -> np.ndarray:
    m, s = x.mean(), x.std()
    return (x - m) / s if s > 0 else x - m


def _load_pooled_etfs(start: str, end: str) -> np.ndarray | None:
    """Load GK variance for sector ETFs, remove first PC, pool residuals."""
    try:
        from sklearn.decomposition import PCA
        gk_list = []
        for tkr in SECTOR_ETFS:
            try:
                df = load_spy_daily(start=start, end=end, ticker=tkr)
                gk = compute_garman_klass_variance(df).values.astype(np.float64)
                gk_list.append(gk)
            except Exception:
                pass
        if not gk_list:
            return None
        # Align to common length (intersection)
        min_len = min(len(g) for g in gk_list)
        mat = np.column_stack([g[-min_len:] for g in gk_list])
        finite_rows = np.all(np.isfinite(mat), axis=1)
        mat = mat[finite_rows]
        if mat.shape[0] < 100:
            return None
        # Standardise columns then remove first PC
        from sklearn.preprocessing import StandardScaler
        mat_std = StandardScaler().fit_transform(mat)
        pca = PCA(n_components=1)
        pca.fit(mat_std)
        residuals = mat_std - pca.transform(mat_std) @ pca.components_
        return residuals.flatten()
    except Exception as exc:
        warnings.warn(f"Pooled ETF analysis failed: {exc}", UserWarning)
        return None


# ---------------------------------------------------------------------------
# Per-dataset analysis
# ---------------------------------------------------------------------------

def analyse_dataset(y: np.ndarray, name: str) -> dict:
    y = y[np.isfinite(y)]
    N = len(y)
    y_std = _standardise(y)

    skew, se_skew = compute_sample_skewness(y_std)
    a_hat, c3_hat, d_hat, nll = fit_quartic_potential_mle(y_std)
    bis = check_bistability(a_hat, c3_hat, d_hat)
    bistable = bis["is_bistable"]
    crit_excess = bis["crit_sq_excess"]

    return {
        "dataset": name,
        "N": N,
        "skewness": skew,
        "skew_se": se_skew,
        "a_hat": a_hat,
        "c3_hat": c3_hat,
        "d_hat": d_hat,
        "neg_log_lik": nll,
        "bistable": bistable,
        "crit_sq_excess": crit_excess,
    }


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp9():
    print("=" * 60)
    print("Experiment 9: Quartic potential analysis")
    print("=" * 60)

    rows = []

    # Dataset 1: SPY 2010-2024
    print("\n[1] SPY daily 2010-2024")
    try:
        gk1 = _load_spy_gk("2010-01-01", "2024-12-31")
        r1 = analyse_dataset(gk1, "SPY 2010-2024")
    except Exception as exc:
        warnings.warn(f"SPY 2010-2024 failed: {exc}", UserWarning)
        rng = np.random.default_rng(0)
        gk1 = np.abs(rng.standard_normal(3773))
        r1 = analyse_dataset(gk1, "SPY 2010-2024 [synthetic]")
    rows.append(r1)
    print(f"  N={r1['N']}  skew={r1['skewness']:.4f}±{r1['skew_se']:.4f}  "
          f"a={r1['a_hat']:.4f}  c3={r1['c3_hat']:.4f}  d={r1['d_hat']:.4f}  "
          f"bistable={r1['bistable']}")

    # Dataset 2: SPY 2010-2026 (up to today's latest available)
    print("\n[2] SPY daily 2010-2026")
    try:
        gk2 = _load_spy_gk("2010-01-01", "2026-12-31")
        r2 = analyse_dataset(gk2, "SPY 2010-2026")
    except Exception as exc:
        warnings.warn(f"SPY 2010-2026 failed: {exc}", UserWarning)
        rng = np.random.default_rng(1)
        gk2 = np.abs(rng.standard_normal(4154))
        r2 = analyse_dataset(gk2, "SPY 2010-2026 [synthetic]")
    rows.append(r2)
    print(f"  N={r2['N']}  skew={r2['skewness']:.4f}±{r2['skew_se']:.4f}  "
          f"a={r2['a_hat']:.4f}  c3={r2['c3_hat']:.4f}  d={r2['d_hat']:.4f}  "
          f"bistable={r2['bistable']}")

    # Dataset 3: Pooled ETF idiosyncratic variance
    print("\n[3] Pooled sector-ETF idiosyncratic variance (PCA residual, 2010-2024)")
    print("    Reproducibility gap: uses top-20 SPDR sector ETFs as S&P 500 proxy.")
    pooled = _load_pooled_etfs("2010-01-01", "2024-12-31")
    if pooled is not None and len(pooled) > 200:
        r3 = analyse_dataset(pooled, "Pooled ETF idiosyncratic")
        print(f"  N={r3['N']}  skew={r3['skewness']:.4f}  bistable={r3['bistable']}")
    else:
        warnings.warn("Pooled ETF data unavailable. Generating synthetic.", UserWarning)
        rng = np.random.default_rng(2)
        pooled_syn = rng.standard_normal(5000)
        r3 = analyse_dataset(pooled_syn, "Pooled [synthetic]")
        print(f"  N={r3['N']} [synthetic]")
    rows.append(r3)

    # Save table
    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "exp9_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")

    # Figure: fitted density vs histogram for SPY 2010-2024
    y_std1 = _standardise(gk1[np.isfinite(gk1)])
    a_, c3_, d_ = r1["a_hat"], r1["c3_hat"], r1["d_hat"]
    y_grid = np.linspace(y_std1.min() - 0.5, y_std1.max() + 0.5, 400)
    try:
        Z, p_vals = stationary_density(y_grid, a_, c3_, d_)
    except Exception:
        p_vals = np.exp(-quartic_potential(y_grid, a_, c3_, d_))
        p_vals /= np.trapz(p_vals, y_grid)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y_std1, bins=60, density=True, alpha=0.5, label="Empirical")
    ax.plot(y_grid, p_vals, "r-", linewidth=2, label="Fitted quartic")
    ax.set_xlabel("Standardised GK variance")
    ax.set_ylabel("Density")
    ax.set_title("Exp 9 – SPY 2010-2024: empirical vs quartic-potential density")
    ax.legend()
    fig.tight_layout()
    out_fig = os.path.join(RESULTS_DIR, "exp9_figure.png")
    fig.savefig(out_fig, dpi=100)
    plt.close(fig)
    print(f"Figure saved to {out_fig}")

    return df


if __name__ == "__main__":
    run_exp9()
