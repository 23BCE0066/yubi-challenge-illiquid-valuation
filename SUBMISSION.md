# Technical Submission — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration  
**Candidate Name:** Mehul Goyal  
**Institution & Roll Identifier:** VIT Vellore | 23BCE0066  
**GitHub Repository Link:** https://github.com/23BCE0066/yubi-challenge-illiquid-valuation  
**Target Commit Hash:** Frozen target commit on `main` (submitted with coordinator SHA)  

## 1. Problem Definition
Over 90% of corporate bonds do not trade daily. Point prices alone are unsafe for mark-to-market accounting, collateral haircuts, or wealth advisory: a thinly traded `BBB-` NBFC bond with stale prints carries far higher epistemic uncertainty than a liquid `AAA` PSU bond. The task is to infer fair credit spreads and prices for illiquid debt while outputting **mathematically calibrated, liquidity-aware prediction intervals** resilient to regime shifts.

## 2. Solution Approach with Use Case
Execution follows five deterministic steps:
1. Ingest bond term sheets and causally ordered historical trades (`as_of_date`).
2. Extract local comparables via time-decayed rating/tenor/sector similarity, computing Kish effective sample size ($N_{\text{eff}}$).
3. Predict point spreads and conditional quantiles via a Hierarchical Credibility Prior blended with Monotone GBDT.
4. Calibrate asymmetric intervals via **Liquidity-Adaptive Conformalized Quantile Regression (CQR)** with **Online Adaptive Conformal Inference (ACI)**, converting spread bounds to exact clean/dirty prices.
5. Verify all five system invariants before releasing valuations.

**Trade-off:** Chose Bühlmann–Straub shrinkage + Monotone GBDT + CQR over neural nets or MCMC Bayesian GLMs. Neural models overfit cold-start issuers without deterministic monotonicity; MCMC violates batch latency SLAs.

## 3. User Interface Design
Provides a deterministic CLI (`python3 -m src.main --alpha 0.10 [--input-csv ...] [--output-json ...]`) and typed `ValuationResult` JSON output containing spread mid/bounds, clean/dirty price intervals, Modified Duration, DV01, $N_{\text{eff}}$, and liquidity-stratified coverage diagnostics.

## 4. System Architecture & Technical Approach
* **Bond Math (`bond_math.py`)**: Exact `ACT/365`, `ACT/360`, `ACT/ACT`, `30/360` conventions, Nelson–Siegel–Svensson sovereign curves, accrued interest, DV01, and Brent YTM inversion.
* **Comparables (`comparables.py`)**: Exponential kernel over trade age ($\tau_{1/2}=30\text{d}$), rating/tenor distance, and sector/issuer affinity yields $N_{\text{eff}} = (\sum w)^2 / \sum w^2$.
* **Valuation (`valuation.py`)**: Stage 1 fits empirical Bayes credibility (`Rating -> Rating×Sector -> Issuer`) with Pool-Adjacent-Violators monotonicity, blended with causal comparables by $w_c = \min(0.70, N_{\text{eff}}/(N_{\text{eff}}+6))$. Stage 2 fits `HistGradientBoostingRegressor` with `monotonic_cst=+1` (`squared_error` point model + $\alpha/2, 1-\alpha/2$ quantile tail models) and non-crossing clamping.
* **Calibration (`calibration.py`)**: Scales residuals by $m(x) = 1 + 0.90/\sqrt{N_{\text{eff}}+0.5} + 0.008\cdot\text{staleness} + 0.45/\sqrt{\text{trades}+1} + 1.80\cdot\text{vol}$, applies Mondrian volatility quantiles, and updates $\alpha_{t+1} = \alpha_t + \eta(\alpha - \text{err}_t)$ causally online.

## 5. Invariants, Concurrency & Edge Conditions
`invariants.py` enforces five non-negotiable invariants:
1. **Temporal Zero-Leakage**: Strict $\max(\text{train}) < \min(\text{cal})$ and $\max(\text{cal}) < \min(\text{test})$.
2. **Financial Ordering**: Finite positive prices/spreads, $s_{\text{low}} \le s_{\text{mid}} \le s_{\text{high}}$, $P_{\text{low}} \le P_{\text{mid}} \le P_{\text{high}}$, $P_{\text{dirty}} \ge P_{\text{clean}}$.
3. **Rating Monotonicity**: Ceteris paribus downgrades (`AAA -> BBB-`) never lower spread.
4. **Epistemic Sparsity Monotonicity**: Lower $N_{\text{eff}}$ strictly widens prediction intervals.
5. **Conformal Coverage Floor**: Out-of-sample coverage holds within finite-sample slack of $1-\alpha$.

Adversarial tests cover 15-year zero-coupon `BBB-` shocks (`365d` stale, $N_{\text{eff}}=0$), corrupted models, CSV edge cases, and multi-seed runs.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on Python 3.11.4 (macOS) over a 24-month multi-regime dataset (`4,420` observations: `2,076` Normal train / `989` Rate-Hike cal / `1,355` Credit-Crunch + cold-start test, $\alpha=0.10$):
* **Accuracy**: `MAE = 46.20 bps`, `RMSE = 61.38 bps`.
* **Calibration vs. Raw Baseline**: Empirical coverage **91.0%** (target 90.0%) vs. **65.7%** uncalibrated; **Winkler score 271.20 bps** vs. **335.37 bps**.
* **Liquidity Stratification**: Liquid (`>=6` trades) **90.9%** (`143.8 bps` width); Semi-illiquid (`2-5`) **91.1%** (`215.9 bps`); Illiquid (`0-1`) **90.7%** (`308.4 bps`).
* **Throughput (2,000 bonds)**: **1,831.1 bonds/sec** (`p50=43.63 ms`, `p95=126.22 ms`, `p99=166.79 ms` per 100 bonds).

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-offs**: Vectorized comparable matrices trade $O(N_{\text{obs}})$ memory for low query latency; non-crossing clamping prioritizes strict monotonicity over raw quantile rearrangement.
* **10× Bottlenecks & Remediation**: At 10× scale (`50k` prints, `20k` targets), `ComparablesIndex.query_batch` hits an $O(N_{\text{obs}}\cdot N_{\text{tgt}})$ scan and Python cash-flow discounting becomes CPU-bound. Remediation: replace brute-force scan with date-partitioned HNSW/KD-tree indexing, vectorize discounting in NumPy/Cython, and shard stateless worker batches.

## 8. AI Assistance Audit Log (Mandatory)
* **Tools Used**: Antigravity (Gemini) for scaffolding, tests, and quantitative debugging.
* **Diagnosed Flaws & Fixes**:
  1. Static split conformal calibration assumed exchangeability across Rate-Hike and Credit-Crunch regimes, collapsing coverage to **76.1%** (`91.33 bps` MAE); fixed with causal comparable anchoring + online ACI feedback (**91.0%** coverage, `46.20 bps` MAE).
  2. `HistGradientBoostingRegressor(loss="quantile")` overwrites leaf quantiles post-split without re-propagating `monotonic_cst` bounds, breaking rating monotonicity by up to `1.19 bps`; caught by our invariant suite and fixed via `loss="squared_error"` point estimation with non-crossing clamping.
