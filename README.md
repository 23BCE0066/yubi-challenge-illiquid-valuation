# Yubi Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Deterministic fixed-income valuation and distribution-free uncertainty calibration engine for thinly traded corporate debt instruments.

## Architecture & Execution Flow

1. **Deterministic Bond Math (`src/bond_math.py`)**: Exact `ACT/365`, `ACT/360`, `ACT/ACT`, and `30/360` day-count fractions, Nelson–Siegel–Svensson sovereign yield curve, cash-flow schedule builder, clean/dirty pricing, Modified Duration, DV01, and Brent-method YTM inversion.
2. **Causal Market Microstructure Comparables (`src/comparables.py`)**: Vectorized exponential time-decay and rating/tenor/sector kernel computing strictly causal comparable spreads, dispersion, and Kish effective sample size ($N_{\text{eff}}$).
3. **Two-Stage Valuation (`src/valuation.py`)**:
   - *Stage 1*: Bühlmann–Straub **Hierarchical Credibility Prior** (`Rating -> Rating x Sector -> Issuer`) with Pool-Adjacent-Violators (PAVA) rating monotonicity, credibility-blended with causal market comparables.
   - *Stage 2*: **Monotone Quantile Gradient Boosting** (`HistGradientBoostingRegressor` with `monotonic_cst` on credit rating, tenor, staleness, leverage, illiquidity, and volatility) + quantile rearrangement.
4. **Adaptive Uncertainty Calibration (`src/calibration.py`)**: **Liquidity- & Regime-Adaptive Conformalized Quantile Regression (CQR)** combined with **Online Adaptive Conformal Inference (ACI)** and Mondrian volatility bucketing, mapping spread intervals `[s_low, s_mid, s_high]` to clean/dirty bond prices.
5. **Formal Invariant Verifier (`src/invariants.py`)**: Enforces temporal zero-leakage, positive finite price/spread ordering, ceteris paribus rating monotonicity, epistemic sparsity widening ($N_{\text{eff}} \downarrow \implies \text{width} \uparrow$), and out-of-sample conformal coverage bounds.

## Repository Structure

```text
yubi-challenge-illiquid-valuation/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── benchmark.py
│   ├── bond_math.py
│   ├── calibration.py
│   ├── comparables.py
│   ├── config.py
│   ├── invariants.py
│   ├── main.py
│   ├── simulator.py
│   └── valuation.py
└── tests/
    ├── test_adversarial.py
    ├── test_bond_math.py
    ├── test_calibration.py
    └── test_valuation.py
```

## One-Command Execution

Run the full automated test suite (23 unit, invariant, and adversarial tests) followed by the end-to-end valuation, calibration, and 10× latency benchmark pipeline:

```bash
make run
```

Or via Docker (reproducible pinned `python:3.11-slim` environment):

```bash
make docker-run
```

### Optional CLI Usage (Custom Out-of-Sample CSV)

```bash
python3 -m src.main --alpha 0.10 --input-csv path/to/bonds.csv --output-json out/report.json
```
