# qca-synthetic-validation-of-friction-exponent-recovery

Quantitative research repository implementing 13 experiments on the
identification of response kernels, friction exponents, and non-equilibrium
structure in financial time series, based on generalized Langevin equation (GLE)
models and fluctuation-dissipation theorem (FDT) analysis.

---

## Repository Structure

```
.
├── data/           # Data loading utilities (Massive API, yfinance)
├── src/            # Core modules (GLE simulation, FDT analysis, Bayesian kernel, potential fitting)
├── exp/            # 13 standalone experiment scripts (exp_1 … exp_13)
├── tests/          # pytest test suite (29 tests)
├── results/        # Outputs: CSVs, PNGs, RESULTS.md
├── AGENTS.md       # Persistent memory for this project
└── README.md
```

---

## Experiments

| # | Title | Key Method |
|---|-------|-----------|
| 1 | Friction exponent recovery (synthetic GLE) | Log-periodogram OLS, MC study |
| 2 | Equilibrium vs athermal FDT discrimination | Frequency-resolved FDT ratio X̂(ω) |
| 3 | Monte Carlo power study for FDT test (T3) | 600-rep slope/spread test, power curves |
| 4 | Bayesian two-exponent kernel on FI-2010 | NUTS/HMC, PyMC, L=100 lag truncation |
| 5 | Prior-sensitivity for FI-2010 Bayesian fit | Three prior families, Δβ interval |
| 6 | AAPL NBBO Bayesian kernel replication | 20 ms NBBO, 89 997 obs, same model |
| 7 | Cross-dataset robustness (FX + crypto) | EUR/USD, BTC, SPY; shrinkage audit |
| 8 | Forward-variance hump/overshoot test (T4) | Posterior draws, O statistic |
| 9 | Quartic potential asymmetry/bistability (SPY) | MLE of U(y), LR bootstrap |
| 10 | Potential-moment sweep (asymmetric quartic) | Numerical integration, E[V], Skew[V] |
| 11 | Leverage-kernel simulation study | Euler-Maruyama SDE, stationary moments |
| 12 | Leverage term-structure test (T5, SPY daily) | C(τ) term structure, 5000 surrogates |
| 13 | Zumbach asymmetry test (T6, FI-2010) | A(τ) directional asymmetry, time-reversal |

---

## Quick Start

### 1. Environment

```bash
pip install numpy pandas scipy statsmodels matplotlib seaborn pymc arviz \
            arch hmmlearn ruptures scikit-learn quantstats massive yfinance joblib
```

### 2. API key (Massive)

```bash
export MASSIVE_API_KEY=<your-key>
```

### 3. Run all tests

```bash
cd /workspace/project
python -m pytest tests/ -v
```

Expected output: **29 passed**.

### 4. Run individual experiments

```bash
python exp/exp_1_friction_recovery.py
python exp/exp_10_potential_sweep.py
# ... etc.
```

Results (CSV + PNG) are written to `results/`.

---

## Key Results Summary

- **Exp 1:** Estimator SD ∝ N^{−1/2} confirmed. Persistent spectral-band bias of ≈ −0.044.
- **Exp 2:** FDT ratio slope: athermal −0.41, equilibrium −0.02 — clearly separable.
- **Exp 3:** Slope-test power = 1.00 at every sample size N ≥ 1024.
- **Exp 4–5:** Δβ interval includes zero under admissible prior → no rejection of rough constraint.
- **Exp 6:** Both β₀ and β_∞ essentially unidentified on AAPL 30-minute NBBO window.
- **Exp 7:** Shrinkage ≈ 1 on EUR/USD and SPY 5-min; BTC β_∞ partially identified.
- **Exp 8:** P(O > 0) = 0 → no forward-variance hump detected.
- **Exp 9:** Negative ĉ₃ confirms asymmetry; no bistability in SPY or pooled equity.
- **Exp 10:** Cubic asymmetry shifts mean and skewness of V = exp(Y) monotonically.
- **Exp 11:** Delayed leverage (g = 6, ρ = −0.9) increases SD(V) by ≈ 5.8 %.
- **Exp 12:** L = 12.6 vs surrogate 95th pct = 116.5; null not rejected (p = 0.557).
- **Exp 13:** Zumbach asymmetry framework validated on synthetic data.

See `results/RESULTS.md` for full numerical tables and figure references.

---

## Data Notes

- **FI-2010** (`Train_Dst_NoAuction_ZScore_CF_1.txt`): Proprietary benchmark file.
  When absent, a synthetic substitute is used and results are flagged accordingly.
- **AAPL NBBO**: Retrieved via Massive API (requires valid `MASSIVE_API_KEY`).
- **SPY daily/intraday**: Retrieved via Massive API.
- **EUR/USD, BTC/USD**: Massive API (FX) and yfinance (crypto).

---

## Citation Conventions

Custom implementations include the comment `# Custom — Context7 found no library
equivalent`. Library-backed computations cite the source, e.g.:
`# Using scipy.signal.periodogram — Context7 confirmed`.
