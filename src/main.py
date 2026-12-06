"""End-to-end CLI pipeline for Illiquid Asset Valuation & Uncertainty Calibration."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.benchmark import run_latency_benchmark
from src.bond_math import NelsonSiegelSvenssonCurve, price_from_yield, year_fraction
from src.calibration import AdaptiveConformalCalibrator, evaluate_calibration
from src.comparables import ComparablesIndex
from src.config import BondObservation, BondSpec, DayCountConvention
from src.invariants import (
    verify_conformal_coverage_bound,
    verify_epistemic_uncertainty_monotonicity,
    verify_rating_monotonicity,
    verify_temporal_split_zero_leakage,
    verify_valuation_outputs,
)
from src.simulator import curve_for_regime, simulate_market_observations
from src.valuation import MonotoneSpreadValuationModel


def load_observations_from_csv(csv_path: Path) -> List[BondObservation]:
    """Optional CSV loader for external out-of-sample evaluation datasets."""
    rows: List[BondObservation] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            as_of = date.fromisoformat(row["as_of_date"])
            bond = BondSpec(
                isin=row["isin"],
                issuer=row["issuer"],
                sector=row["sector"],
                rating=row["rating"],
                issue_date=date.fromisoformat(row["issue_date"]),
                maturity_date=date.fromisoformat(row["maturity_date"]),
                coupon_rate=float(row["coupon_rate"]),
                frequency=int(row.get("frequency") or 2),
                face_value=float(row.get("face_value") or 100.0),
                day_count=DayCountConvention(row.get("day_count") or "ACT/365"),
            )
            regime = row.get("regime") or "NORMAL"
            obs_spread_bps = float(row["observed_spread_bps"])
            curve = curve_for_regime(regime)
            tenor = year_fraction(as_of, bond.maturity_date, bond.day_count)
            obs_yield = float(row["observed_yield"]) if "observed_yield" in row and row["observed_yield"] else curve.zero_rate(tenor) + obs_spread_bps / 10000.0
            if "observed_clean_price" in row and row["observed_clean_price"]:
                clean_px = float(row["observed_clean_price"])
            else:
                clean_px, _, _, _ = price_from_yield(bond, as_of, obs_yield)
            rows.append(
                BondObservation(
                    bond=bond,
                    as_of_date=as_of,
                    observed_spread_bps=obs_spread_bps,
                    observed_yield=obs_yield,
                    observed_clean_price=clean_px,
                    days_since_last_trade=float(row["days_since_last_trade"]),
                    trade_count_30d=int(row["trade_count_30d"]),
                    bid_ask_proxy_bps=float(row["bid_ask_proxy_bps"]),
                    market_vol_regime=float(row["market_vol_regime"]),
                    issuer_leverage=float(row["issuer_leverage"]),
                    regime=regime,
                )
            )
    rows.sort(key=lambda o: (o.as_of_date, o.bond.isin))
    return rows


def split_walk_forward(
    observations: Sequence[BondObservation],
    train_frac: float = 0.50,
    cal_frac: float = 0.25,
) -> Tuple[List[BondObservation], List[BondObservation], List[BondObservation]]:
    """Split time-ordered observations strictly by unique date boundaries (zero leakage)."""
    unique_dates = sorted({o.as_of_date for o in observations})
    if len(unique_dates) < 3:
        raise ValueError("Need at least 3 distinct dates for train/cal/test walk-forward split")

    i_train = max(1, int(len(unique_dates) * train_frac))
    i_cal = max(i_train + 1, int(len(unique_dates) * (train_frac + cal_frac)))
    if i_cal >= len(unique_dates):
        i_cal = len(unique_dates) - 1
        i_train = max(1, i_cal - 1)

    train_cutoff = unique_dates[i_train - 1]
    cal_cutoff = unique_dates[i_cal - 1]

    train_obs = [o for o in observations if o.as_of_date <= train_cutoff]
    cal_obs = [o for o in observations if train_cutoff < o.as_of_date <= cal_cutoff]
    test_obs = [o for o in observations if o.as_of_date > cal_cutoff]
    return train_obs, cal_obs, test_obs


def run_pipeline(
    alpha: float = 0.10,
    seed: int = 42,
    input_csv: Optional[Path] = None,
    output_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Execute training, calibration, invariant verification, and 10x latency benchmarking."""
    if input_csv is not None:
        observations = load_observations_from_csv(input_csv)
    else:
        observations = simulate_market_observations(n_issuers=80, bonds_per_issuer=3, n_months=24, seed=seed)

    train_obs, cal_obs, test_obs = split_walk_forward(observations)
    verify_temporal_split_zero_leakage(train_obs, cal_obs, test_obs)

    # Strictly causal comparables lookup: train uses train; cal uses train+cal; test uses train+cal+test (causal <= date)
    train_index = ComparablesIndex(train_obs)
    train_comps = train_index.query_batch(train_obs)

    cal_index = ComparablesIndex(train_obs + cal_obs)
    cal_comps = cal_index.query_batch(cal_obs)

    full_index = ComparablesIndex(train_obs + cal_obs + test_obs)
    test_comps = full_index.query_batch(test_obs)

    model = MonotoneSpreadValuationModel(alpha=alpha, random_state=seed)
    model.fit(train_obs, train_comps)

    raw_cal = model.predict_raw(cal_obs, cal_comps)
    calibrator = AdaptiveConformalCalibrator(alpha=alpha)
    calibrator.fit(cal_obs, cal_comps, raw_cal)

    raw_test = model.predict_raw(test_obs, test_comps)
    curves_by_regime: Dict[str, NelsonSiegelSvenssonCurve] = {
        reg: curve_for_regime(reg) for reg in ("NORMAL", "RATE_HIKE", "CREDIT_CRUNCH")
    }
    for obs in test_obs:
        if obs.regime not in curves_by_regime:
            curves_by_regime[obs.regime] = curve_for_regime("NORMAL")

    valuations = calibrator.predict_walk_forward_online(test_obs, test_comps, raw_test, curves_by_regime)
    metrics = evaluate_calibration(test_obs, valuations, raw_test, alpha=alpha)

    # Formal Invariant Checks
    verify_valuation_outputs(valuations)
    probe_n = min(15, len(test_obs))
    verify_rating_monotonicity(model, test_obs[:probe_n], test_comps[:probe_n])
    verify_epistemic_uncertainty_monotonicity(
        model, calibrator, test_obs[:probe_n], test_comps[:probe_n], curves_by_regime
    )
    verify_conformal_coverage_bound(metrics)

    # 10x Latency Benchmark
    bench = run_latency_benchmark(
        model=model,
        calibrator=calibrator,
        comp_index=full_index,
        test_obs=test_obs,
        curves_by_regime=curves_by_regime,
        target_scale_count=2000,
        batch_size=100,
    )

    summary: Dict[str, object] = {
        "splits": {"train": len(train_obs), "calibration": len(cal_obs), "test": len(test_obs)},
        "calibration_metrics": asdict(metrics),
        "conformal_multipliers": {
            "global_gamma": calibrator.global_gamma,
            "gamma_low_vol": calibrator.gamma_low_vol,
            "gamma_high_vol": calibrator.gamma_high_vol,
        },
        "latency_benchmark": asdict(bench),
        "sample_valuations": [
            {
                "isin": v.isin,
                "rating": v.rating,
                "sector": v.sector,
                "tenor_years": round(v.tenor_years, 2),
                "spread_mid_bps": round(v.predicted_spread_bps, 2),
                "spread_interval_bps": [round(v.spread_lower_bps, 2), round(v.spread_upper_bps, 2)],
                "clean_price_mid": round(v.clean_price_mid, 4),
                "clean_price_interval": [round(v.clean_price_lower, 4), round(v.clean_price_upper, 4)],
                "effective_comparables": round(v.effective_comparables, 2),
            }
            for v in valuations[:5]
        ],
        "invariants_verified": [
            "temporal_zero_leakage",
            "finite_positive_price_spread_ordering",
            "ceteris_paribus_rating_monotonicity",
            "epistemic_sparsity_widening",
            "conformal_coverage_bound",
        ],
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Illiquid Fixed-Income Valuation & Uncertainty Calibration")
    parser.add_argument("--alpha", type=float, default=0.10, help="Miscoverage rate (default 0.10 -> 90%% intervals)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic simulation seed")
    parser.add_argument("--input-csv", type=Path, default=None, help="Optional CSV dataset path")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    summary = run_pipeline(alpha=args.alpha, seed=args.seed, input_csv=args.input_csv, output_json=args.output_json)
    m = summary["calibration_metrics"]
    b = summary["latency_benchmark"]

    print("=== Yubi Problem 2: Illiquid Fixed-Income Valuation & Uncertainty Calibration ===")
    print(f"Splits (train / cal / test): {summary['splits']['train']} / {summary['splits']['calibration']} / {summary['splits']['test']}")
    print(f"Point Accuracy       : MAE = {m['mae_bps']:.2f} bps | RMSE = {m['rmse_bps']:.2f} bps")
    print(f"Target Coverage      : {m['target_coverage']:.1%}")
    print(f"Empirical Coverage   : {m['empirical_coverage']:.1%}  (Uncalibrated Quantile Baseline: {m['raw_quantile_coverage']:.1%})")
    print(f"Winkler Score (bps)  : {m['winkler_score_bps']:.2f}   (Uncalibrated Quantile Baseline: {m['raw_winkler_score_bps']:.2f})")
    print(f"Median Width (bps)   : {m['median_width_bps']:.2f}   (Raw: {m['raw_median_width_bps']:.2f})")
    print(f"Coverage by Liquidity: { {k: round(v, 3) for k, v in m['coverage_by_liquidity'].items()} }")
    print(f"Width by Liquidity   : { {k: round(v, 1) for k, v in m['width_by_liquidity'].items()} }")
    print(f"Throughput (2k bonds): {b['throughput_bonds_per_sec']:.1f} bonds/s | p50={b['p50_ms_per_batch_100']:.2f}ms | p95={b['p95_ms_per_batch_100']:.2f}ms | p99={b['p99_ms_per_batch_100']:.2f}ms per 100 bonds")
    print(f"All 5 System Invariants: VERIFIED PASS")
    print("\nSample Bond Valuations (first 3):")
    for row in summary["sample_valuations"][:3]:
        print(" ", json.dumps(row))


if __name__ == "__main__":
    main()
