# Project: GLE / FDT / Volatility Experiments

## Repository Layout

```
src/                   – reusable modules (no PyMC)
  gle_simulation.py    – GLE spectral synthesis, friction-exponent estimation, MC
  fdt_analysis.py      – FDT-ratio estimator, athermal / equilibrium trajectory generators
  potential_analysis.py– quartic potential, stationary density, MLE, bistability
  leverage_analysis.py – SV model Euler-Maruyama, leverage sweep, term structure
  zumbach_analysis.py  – Zumbach asymmetry statistic, surrogate tests

exp/                   – standalone experiment scripts (if __name__ == "__main__": main())
  exp_1_friction_recovery.py   – MC alpha-hat estimation study
  exp_2_fdt_discrimination.py  – athermal vs equilibrium FDT-ratio comparison
  exp_3_fdt_power.py           – power of the FDT-ratio slope test (joblib parallel)
  exp_10_potential_sweep.py    – quartic-potential c3 sweep, moments of V=exp(Y)
  exp_11_leverage_simulation.py– leverage SDE parameter sweep (g, rho heatmap)

tests/
  test_synthetic.py    – 12 pytest tests, no mocks, fixed seeds

results/               – output CSV tables and PNG figures
data/                  – (currently empty; external data loaded at runtime)
```

## Key Design Decisions

### Spectral Synthesis (GLE)
- `simulate_gle_spectral`: generate unit white noise → rfft → multiply by
  sqrt(S_Y(omega)) → irfft.  DC component forced to zero (zero-mean process).
- `S_Y(omega) = sigma^2 / (lambda^2 + omega^{2*alpha} + 2*lambda*omega^alpha*cos(alpha*pi/2))`.

### Friction Exponent Estimation
- Log-periodogram OLS in the band `band_frac` of Nyquist.
- `S_Y ~ omega^{-2*alpha}` → slope b → `alpha_hat = -b/2`.

### FDT Ratio — Critical Implementation Detail
- `estimate_fdt_ratio` uses **geometric mean** (mean of log X_hat) in each
  log-frequency bin.  Arithmetic mean gives severely biased slopes because
  periodogram ordinates are chi-squared (exponential) distributed, leading to
  Jensen's inequality distortion.
- With geometric mean binning, athermal slope ≈ alpha-1 and equilibrium slope ≈ 0,
  as expected theoretically.

### Kernel Fourier Transform Convention
- `Re[K_hat(i*omega)]` for K(t)=t^{-alpha}/Gamma(1-alpha) uses the one-sided
  Fourier transform with exp(-i*omega*t):
    `Re[K_hat] = omega^{alpha-1} * cos((1-alpha)*pi/2)  = omega^{alpha-1} * sin(alpha*pi/2)`
- This formula is used consistently in both `generate_equilibrium_trajectory`
  and `estimate_fdt_ratio`.

### Equilibrium Model (exp_2 / exp_3)
- Athermal model A: alpha_A = 0.6 → S_Y ~ omega^{-1.2}
- Equilibrium model B: alpha_B = 0.2 → S_Y ~ omega^{-1.2} (same roughness)
- Under FDT: X_hat ~ const; under athermal: X_hat ~ omega^{alpha-1}

### Quartic Potential
- `stationary_density` integrates on [-20, 20] with `scipy.integrate.quad`.
- `stationary_moments_V` integrates E[exp(k*Y)] for k=1,2,3.
- `fit_quartic_potential_mle` uses L-BFGS-B with bound d > 0.

### Leverage Model
- Euler-Maruyama loop; correlated increments via dW_Y = rho*dW_X + sqrt(1-rho^2)*dW_Z.
- `run_leverage_sweep` computes % change from baseline (g=0, rho=0).

## Test Suite
Run with: `python -m pytest tests/ -v`
29 tests pass in < 1 second with fixed seeds (no PyMC sampling in tests).

## Dependencies
numpy, scipy, statsmodels, matplotlib, seaborn, pandas, joblib, pytest,
pymc>=5.25, pytensor>=2.31, arviz>=0.23, yfinance, massive

## Running Experiments
```bash
python exp/exp_1_friction_recovery.py    # slow: 40 reps × 5 N × 2 alpha
python exp/exp_2_fdt_discrimination.py   # ~15s
python exp/exp_4_bayesian_fi2010.py      # ~5-10 min (PyMC NUTS)
python exp/exp_5_prior_sensitivity.py    # ~15-30 min (3 PyMC fits)
python exp/exp_6_aapl_nbbo.py           # requires MASSIVE_TOKEN env var; synthetic fallback
python exp/exp_7_cross_dataset.py        # ~15-20 min (3 PyMC fits + yfinance)
python exp/exp_8_hump_overshoot.py       # ~5-10 min (PyMC NUTS)
python exp/exp_9_quartic_potential.py    # ~1-2 min (MLE fitting)
python exp/exp_12_leverage_termstructure.py  # ~2-3 min (5000 surrogates)
python exp/exp_13_zumbach.py             # ~2-3 min (2000 surrogates)
```
All results saved to `results/`.

## New Source Modules (added in second session)

| File | Purpose |
|------|---------|
| `src/bayesian_kernel.py` | Two-exponent kernel G(t)=c0·t^(β0-1)·exp(-μt)+c_inf·t^(βinf-1), lag matrix, PyMC NUTS |
| `src/fi2010_loader.py`   | FI-2010 LOB loader, OFI, rolling RV, synthetic fallback |
| `src/spy_loader.py`      | SPY/equity download (yfinance primary, Massive API fallback) |

### Bayesian Kernel Key Facts
- `build_lag_matrix(xi, L)` → `(T-L, L)`: row i = `[xi[L-1+i], ..., xi[i]]`
- Column l of lag matrix: `xi[L-1-l : T-1-l]` (lag l+1)
- PyMC graph: `g = c0·t^(β0-1)·exp(-μt) + c_inf·t^(βinf-1)`; `Y_hat = Phi @ g`
- Prior specs: `admissible`, `informative_b0high`, `uniform`
- `_beta_params_from_mean_sd(m, s)`: `κ=m(1-m)/s²-1`, `α=mκ`, `β=(1-m)κ`
- Production: `draws=2000, tune=1000, chains=2`; CI: `draws=1000, tune=500`

### Bistability (potential_analysis.py)
- `check_bistability(a, c3, d)` returns dict `{is_bistable, crit_sq_excess, critical_points}`
- Boundary: c3=-4, a=d=1 → `crit_sq_excess=0`, `is_bistable=False` (strict `>`)
- `compute_sample_skewness(data)` → `(skew, se=sqrt(6/N))` added to module

### External API Usage
```python
from massive import RESTClient
client = RESTClient(api_key=os.getenv('MASSIVE_TOKEN'))  # default key if unset
list(client.list_aggs('SPY', 1, 'day', '2024-01-01', '2024-12-31', limit=50000))
list(client.list_quotes('AAPL', timestamp='2025-01-15', limit=50000))
```
