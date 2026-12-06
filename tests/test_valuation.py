"""Tests for Hierarchical Credibility Prior and Monotone Quantile Spread Model."""

from dataclasses import replace
from datetime import date

import numpy as np

from src.comparables import ComparablesIndex
from src.config import BondObservation, BondSpec
from src.invariants import verify_rating_monotonicity
from src.simulator import simulate_market_observations
from src.valuation import HierarchicalCredibilityPrior, MonotoneSpreadValuationModel


def test_credibility_cold_start_shrinkage_to_rating_sector_prior() -> None:
    obs = simulate_market_observations(n_issuers=30, bonds_per_issuer=2, n_months=8, seed=7)
    prior = HierarchicalCredibilityPrior().fit(obs)

    unseen_bond = BondSpec(
        isin="INE_UNSEEN_01",
        issuer="BRAND_NEW_COLD_START_ISSUER",
        sector="NBFC",
        rating="AA",
        issue_date=date(2023, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon_rate=0.085,
    )
    probe = BondObservation(
        bond=unseen_bond,
        as_of_date=date(2024, 9, 1),
        observed_spread_bps=130.0,
        observed_yield=0.085,
        observed_clean_price=100.0,
        days_since_last_trade=90.0,
        trade_count_30d=0,
        bid_ask_proxy_bps=40.0,
        market_vol_regime=0.12,
        issuer_leverage=3.2,
    )
    pred = prior.predict([probe])[0]
    assert np.isfinite(pred)
    assert pred > 50.0


def test_monotone_model_quantile_ordering_and_rating_monotonicity() -> None:
    obs = simulate_market_observations(n_issuers=45, bonds_per_issuer=2, n_months=12, seed=11)
    idx = ComparablesIndex(obs)
    comps = idx.query_batch(obs)

    model = MonotoneSpreadValuationModel(alpha=0.10, random_state=11).fit(obs, comps)
    raw = model.predict_raw(obs[:50], comps[:50])

    assert np.all(raw.q_low_bps <= raw.q_med_bps)
    assert np.all(raw.q_med_bps <= raw.q_high_bps)
    verify_rating_monotonicity(model, obs[:10], comps[:10])


def test_illiquidity_and_leverage_monotonic_effects() -> None:
    obs = simulate_market_observations(n_issuers=40, bonds_per_issuer=2, n_months=10, seed=19)
    idx = ComparablesIndex(obs)
    comps = idx.query_batch(obs)
    model = MonotoneSpreadValuationModel(alpha=0.10, random_state=19).fit(obs, comps)

    base = obs[0]
    cs = comps[0]
    low_lev = replace(base, issuer_leverage=1.0, days_since_last_trade=1.0, trade_count_30d=15)
    high_lev = replace(base, issuer_leverage=7.5, days_since_last_trade=120.0, trade_count_30d=0)
    raw = model.predict_raw([low_lev, high_lev], [cs, cs])
    assert raw.q_med_bps[1] >= raw.q_med_bps[0]
