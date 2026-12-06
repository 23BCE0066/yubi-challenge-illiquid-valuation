"""Adversarial stress tests: temporal leakage traps, extreme shocks, cold-start staleness, and throughput."""

from dataclasses import replace
from datetime import date

import pytest

from src.benchmark import run_latency_benchmark
from src.calibration import AdaptiveConformalCalibrator
from src.comparables import ComparablesIndex
from src.config import BondObservation, BondSpec, DayCountConvention
from src.invariants import (
    InvariantViolation,
    verify_rating_monotonicity,
    verify_temporal_split_zero_leakage,
    verify_valuation_outputs,
)
from src.main import run_pipeline, split_walk_forward
from src.simulator import curve_for_regime, simulate_market_observations
from src.valuation import MonotoneSpreadValuationModel


def test_temporal_leakage_detector_catches_contamination() -> None:
    obs = simulate_market_observations(n_issuers=20, bonds_per_issuer=2, n_months=9, seed=3)
    train_obs, cal_obs, test_obs = split_walk_forward(obs)
    # Contaminate train with the newest observation from test
    leaked_train = train_obs + [test_obs[-1]]
    with pytest.raises(InvariantViolation):
        verify_temporal_split_zero_leakage(leaked_train, cal_obs, test_obs)


def test_monotone_violation_detector_catches_broken_model() -> None:
    obs = simulate_market_observations(n_issuers=25, bonds_per_issuer=2, n_months=8, seed=5)
    idx = ComparablesIndex(obs)
    comps = idx.query_batch(obs)
    model = MonotoneSpreadValuationModel(alpha=0.10, random_state=5).fit(obs, comps)

    # Monkey-patch predict_raw to invert spreads on BBB-
    orig_predict = model.predict_raw

    def corrupted_predict(o_list, c_list):
        raw = orig_predict(o_list, c_list)
        for i, o in enumerate(o_list):
            if o.bond.rating == "BBB-":
                raw.q_med_bps[i] = 1.0
        return raw

    model.predict_raw = corrupted_predict  # type: ignore[method-assign]
    with pytest.raises(InvariantViolation):
        verify_rating_monotonicity(model, obs[:3], comps[:3])


def test_adversarial_extreme_illiquidity_and_credit_shock() -> None:
    obs = simulate_market_observations(n_issuers=40, bonds_per_issuer=2, n_months=12, seed=13)
    train_obs, cal_obs, _ = split_walk_forward(obs)
    train_comps = ComparablesIndex(train_obs).query_batch(train_obs)
    cal_comps = ComparablesIndex(train_obs + cal_obs).query_batch(cal_obs)

    model = MonotoneSpreadValuationModel(alpha=0.10, random_state=13).fit(train_obs, train_comps)
    calibrator = AdaptiveConformalCalibrator(alpha=0.10).fit(cal_obs, cal_comps, model.predict_raw(cal_obs, cal_comps))

    extreme_bond = BondSpec(
        isin="INE_SHOCK_999",
        issuer="UNSEEN_DISTRESSED_NBFC",
        sector="REAL_ESTATE",
        rating="BBB-",
        issue_date=date(2020, 3, 1),
        maturity_date=date(2035, 3, 1),
        coupon_rate=0.0,  # Zero-coupon extreme convexity
        frequency=0,
        day_count=DayCountConvention.ACT_ACT,
    )
    shock_obs = BondObservation(
        bond=extreme_bond,
        as_of_date=date(2025, 12, 1),
        observed_spread_bps=900.0,
        observed_yield=0.16,
        observed_clean_price=24.0,
        days_since_last_trade=365.0,
        trade_count_30d=0,
        bid_ask_proxy_bps=250.0,
        market_vol_regime=0.45,
        issuer_leverage=9.5,
        regime="CREDIT_CRUNCH",
    )
    shock_comp = replace(cal_comps[0], effective_comparables=0.0, comp_dispersion_bps=180.0)
    raw = model.predict_raw([shock_obs], [shock_comp])
    curves = {"CREDIT_CRUNCH": curve_for_regime("CREDIT_CRUNCH")}
    vals = calibrator.predict_intervals([shock_obs], [shock_comp], raw, curves)

    verify_valuation_outputs(vals)
    assert vals[0].interval_width_bps > 200.0


@pytest.mark.parametrize("seed", [42, 101, 2026])
def test_multi_seed_end_to_end_pipeline_invariants(seed: int) -> None:
    summary = run_pipeline(alpha=0.10, seed=seed)
    assert summary["calibration_metrics"]["empirical_coverage"] >= 0.86
    assert len(summary["invariants_verified"]) == 5


def test_10x_batch_throughput_meets_latency_sla() -> None:
    obs = simulate_market_observations(n_issuers=50, bonds_per_issuer=2, n_months=12, seed=42)
    train_obs, cal_obs, test_obs = split_walk_forward(obs)
    train_comps = ComparablesIndex(train_obs).query_batch(train_obs)
    cal_comps = ComparablesIndex(train_obs + cal_obs).query_batch(cal_obs)
    full_idx = ComparablesIndex(obs)

    model = MonotoneSpreadValuationModel(alpha=0.10, random_state=42).fit(train_obs, train_comps)
    calibrator = AdaptiveConformalCalibrator(alpha=0.10).fit(cal_obs, cal_comps, model.predict_raw(cal_obs, cal_comps))
    curves = {r: curve_for_regime(r) for r in ("NORMAL", "RATE_HIKE", "CREDIT_CRUNCH")}

    bench = run_latency_benchmark(model, calibrator, full_idx, test_obs, curves, target_scale_count=1000, batch_size=100)
    assert bench.throughput_bonds_per_sec > 500.0
    assert bench.p95_ms_per_batch_100 < 250.0


def test_csv_loader_and_json_export_round_trip(tmp_path) -> None:
    import csv
    import json

    obs = simulate_market_observations(n_issuers=35, bonds_per_issuer=2, n_months=12, seed=77)
    csv_file = tmp_path / "market.csv"
    out_json = tmp_path / "report.json"

    fieldnames = [
        "as_of_date",
        "isin",
        "issuer",
        "sector",
        "rating",
        "issue_date",
        "maturity_date",
        "coupon_rate",
        "frequency",
        "face_value",
        "day_count",
        "observed_spread_bps",
        "days_since_last_trade",
        "trade_count_30d",
        "bid_ask_proxy_bps",
        "market_vol_regime",
        "issuer_leverage",
        "regime",
    ]
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, o in enumerate(obs):
            writer.writerow(
                {
                    "as_of_date": o.as_of_date.isoformat(),
                    "isin": o.bond.isin,
                    "issuer": o.bond.issuer,
                    "sector": o.bond.sector,
                    "rating": o.bond.rating,
                    "issue_date": o.bond.issue_date.isoformat(),
                    "maturity_date": o.bond.maturity_date.isoformat(),
                    "coupon_rate": o.bond.coupon_rate,
                    "frequency": "" if idx % 5 == 0 else o.bond.frequency,
                    "face_value": "" if idx % 5 == 0 else o.bond.face_value,
                    "day_count": "" if idx % 5 == 0 else o.bond.day_count.value,
                    "observed_spread_bps": o.observed_spread_bps,
                    "days_since_last_trade": o.days_since_last_trade,
                    "trade_count_30d": o.trade_count_30d,
                    "bid_ask_proxy_bps": o.bid_ask_proxy_bps,
                    "market_vol_regime": o.market_vol_regime,
                    "issuer_leverage": o.issuer_leverage,
                    "regime": "" if idx % 5 == 0 else o.regime,
                }
            )

    summary = run_pipeline(alpha=0.10, input_csv=csv_file, output_json=out_json)
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["invariants_verified"] == summary["invariants_verified"]
    assert loaded["calibration_metrics"]["empirical_coverage"] >= 0.85
