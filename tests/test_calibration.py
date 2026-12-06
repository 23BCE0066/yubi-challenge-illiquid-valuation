"""Tests for Conformalized Quantile Regression coverage, calibration quality, and liquidity scaling."""

import pytest

from src.calibration import AdaptiveConformalCalibrator, evaluate_calibration
from src.comparables import ComparablesIndex
from src.invariants import (
    verify_conformal_coverage_bound,
    verify_epistemic_uncertainty_monotonicity,
    verify_valuation_outputs,
)
from src.main import split_walk_forward
from src.simulator import curve_for_regime, simulate_market_observations
from src.valuation import MonotoneSpreadValuationModel


@pytest.mark.parametrize("alpha", [0.20, 0.10, 0.05])
def test_conformal_coverage_across_alpha_levels(alpha: float) -> None:
    obs = simulate_market_observations(n_issuers=60, bonds_per_issuer=2, n_months=18, seed=23)
    train_obs, cal_obs, test_obs = split_walk_forward(obs)

    train_idx = ComparablesIndex(train_obs)
    cal_idx = ComparablesIndex(train_obs + cal_obs)
    full_idx = ComparablesIndex(train_obs + cal_obs + test_obs)

    train_comps = train_idx.query_batch(train_obs)
    cal_comps = cal_idx.query_batch(cal_obs)
    test_comps = full_idx.query_batch(test_obs)

    model = MonotoneSpreadValuationModel(alpha=alpha, random_state=23).fit(train_obs, train_comps)
    calibrator = AdaptiveConformalCalibrator(alpha=alpha).fit(cal_obs, cal_comps, model.predict_raw(cal_obs, cal_comps))

    raw_test = model.predict_raw(test_obs, test_comps)
    curves = {r: curve_for_regime(r) for r in ("NORMAL", "RATE_HIKE", "CREDIT_CRUNCH")}
    vals = calibrator.predict_walk_forward_online(test_obs, test_comps, raw_test, curves)

    verify_valuation_outputs(vals)
    verify_epistemic_uncertainty_monotonicity(model, calibrator, test_obs[:10], test_comps[:10], curves)

    metrics = evaluate_calibration(test_obs, vals, raw_test, alpha=alpha)
    verify_conformal_coverage_bound(metrics, max_under_coverage_slack=0.045)
    assert metrics.winkler_score_bps <= metrics.raw_winkler_score_bps + 15.0


def test_illiquid_bucket_has_wider_intervals_than_liquid_bucket() -> None:
    obs = simulate_market_observations(n_issuers=70, bonds_per_issuer=3, n_months=24, seed=42)
    train_obs, cal_obs, test_obs = split_walk_forward(obs)

    train_comps = ComparablesIndex(train_obs).query_batch(train_obs)
    cal_comps = ComparablesIndex(train_obs + cal_obs).query_batch(cal_obs)
    test_comps = ComparablesIndex(train_obs + cal_obs + test_obs).query_batch(test_obs)

    model = MonotoneSpreadValuationModel(alpha=0.10, random_state=42).fit(train_obs, train_comps)
    calibrator = AdaptiveConformalCalibrator(alpha=0.10).fit(cal_obs, cal_comps, model.predict_raw(cal_obs, cal_comps))

    raw_test = model.predict_raw(test_obs, test_comps)
    curves = {r: curve_for_regime(r) for r in ("NORMAL", "RATE_HIKE", "CREDIT_CRUNCH")}
    vals = calibrator.predict_walk_forward_online(test_obs, test_comps, raw_test, curves)
    metrics = evaluate_calibration(test_obs, vals, raw_test, alpha=0.10)

    w_liq = metrics.width_by_liquidity["LIQUID (>=6 trades)"]
    w_semi = metrics.width_by_liquidity["SEMI_ILLIQUID (2-5)"]
    w_illiq = metrics.width_by_liquidity["ILLIQUID (0-1)"]
    assert w_illiq > w_semi > w_liq
