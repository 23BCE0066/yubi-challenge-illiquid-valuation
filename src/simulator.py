"""Multi-regime corporate bond market simulator with realistic trading sparsity and shocks."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Tuple

import numpy as np

from src.bond_math import NelsonSiegelSvenssonCurve, price_from_yield, year_fraction
from src.config import (
    BASE_SECTOR_PREMIUM_BPS,
    BondObservation,
    BondSpec,
    DayCountConvention,
    RATING_ORDER,
    RATING_TO_RANK,
    SECTORS,
)


# Base credit spread (bps) per rating notch over sovereign curve
_RATING_BASE_BPS: Dict[str, float] = {
    "AAA": 38.0,
    "AA+": 58.0,
    "AA": 78.0,
    "AA-": 102.0,
    "A+": 135.0,
    "A": 172.0,
    "A-": 215.0,
    "BBB+": 268.0,
    "BBB": 330.0,
    "BBB-": 410.0,
}


def curve_for_regime(regime: str) -> NelsonSiegelSvenssonCurve:
    """Return sovereign benchmark curve corresponding to macro regime."""
    if regime == "RATE_HIKE":
        return NelsonSiegelSvenssonCurve(beta0=0.0785, beta1=-0.0020, beta2=0.0055)
    if regime == "CREDIT_CRUNCH":
        return NelsonSiegelSvenssonCurve(beta0=0.0745, beta1=-0.0110, beta2=0.0030)
    return NelsonSiegelSvenssonCurve()


def generate_bond_universe(
    n_issuers: int = 80,
    bonds_per_issuer: int = 3,
    seed: int = 42,
    cold_start_issuer_fraction: float = 0.15,
) -> Tuple[List[BondSpec], Dict[str, float], set[str]]:
    """Create a synthetic universe of corporate bonds with latent issuer idiosyncratic risk."""
    rng = np.random.default_rng(seed)
    bonds: List[BondSpec] = []
    issuer_latent_bps: Dict[str, float] = {}
    issuer_leverage_map: Dict[str, float] = {}

    conventions = (
        DayCountConvention.ACT_365,
        DayCountConvention.ACT_360,
        DayCountConvention.THIRTY_360,
        DayCountConvention.ACT_ACT,
    )

    n_cold = max(1, int(n_issuers * cold_start_issuer_fraction))
    cold_issuers: set[str] = set()

    for i in range(n_issuers):
        issuer = f"ISSUER_{i:03d}"
        if i >= n_issuers - n_cold:
            cold_issuers.add(issuer)

        sector = SECTORS[int(rng.integers(0, len(SECTORS)))]
        # Bias ratings slightly toward AA..A with tails in AAA and BBB
        r_idx = int(np.clip(np.round(rng.normal(3.6, 2.2)), 0, len(RATING_ORDER) - 1))
        rating = RATING_ORDER[r_idx]
        issuer_latent_bps[issuer] = float(rng.normal(0.0, 14.0 + 2.5 * r_idx))
        issuer_leverage_map[issuer] = float(np.clip(1.4 + 0.42 * r_idx + rng.normal(0.0, 0.55), 0.6, 8.5))

        for j in range(bonds_per_issuer):
            issue_offset_days = int(rng.integers(365, 1460))
            issue_dt = date(2024, 1, 1) - timedelta(days=issue_offset_days)
            tenor_years = int(rng.choice([2, 3, 5, 7, 10, 12]))
            maturity_dt = date(issue_dt.year + tenor_years + 3, issue_dt.month, min(issue_dt.day, 28))
            coupon = float(np.round(0.068 + (_RATING_BASE_BPS[rating] + BASE_SECTOR_PREMIUM_BPS[sector]) / 10000.0 + rng.normal(0.0, 0.004), 4))
            freq = int(rng.choice([1, 2, 4]))
            conv = conventions[int(rng.integers(0, len(conventions)))]
            isin = f"INE{i:04d}{j:02d}A0{r_idx}"
            bonds.append(
                BondSpec(
                    isin=isin,
                    issuer=issuer,
                    sector=sector,
                    rating=rating,
                    issue_date=issue_dt,
                    maturity_date=maturity_dt,
                    coupon_rate=max(coupon, 0.045),
                    frequency=freq,
                    face_value=100.0,
                    day_count=conv,
                )
            )
    return bonds, issuer_latent_bps, cold_issuers


def simulate_market_observations(
    n_issuers: int = 80,
    bonds_per_issuer: int = 3,
    n_months: int = 24,
    seed: int = 42,
) -> List[BondObservation]:
    """Simulate 24 months of time-ordered bond observations across Normal, Rate-Hike, and Credit-Crunch regimes."""
    rng = np.random.default_rng(seed)
    bonds, issuer_latent, cold_issuers = generate_bond_universe(
        n_issuers=n_issuers,
        bonds_per_issuer=bonds_per_issuer,
        seed=seed,
    )
    issuer_lev = {
        b.issuer: float(np.clip(1.4 + 0.42 * RATING_TO_RANK[b.rating] + rng.normal(0.0, 0.4), 0.6, 8.5))
        for b in bonds
    }

    start_date = date(2024, 1, 5)
    observations: List[BondObservation] = []

    for m in range(n_months):
        as_of = start_date + timedelta(days=30 * m)
        if m < 12:
            regime = "NORMAL"
            vol = float(0.10 + rng.uniform(-0.015, 0.02))
            regime_spread_mult = 1.0
            staleness_mult = 1.0
        elif m < 18:
            regime = "RATE_HIKE"
            vol = float(0.16 + rng.uniform(-0.02, 0.03))
            regime_spread_mult = 1.16
            staleness_mult = 1.25
        else:
            regime = "CREDIT_CRUNCH"
            vol = float(0.25 + rng.uniform(-0.02, 0.05))
            regime_spread_mult = 1.42
            staleness_mult = 1.85

        curve = curve_for_regime(regime)

        for b in bonds:
            # Cold-start issuers appear only in the final test window (months >= 18)
            if b.issuer in cold_issuers and m < 18:
                continue

            if b.maturity_date <= as_of:
                continue
            tenor = year_fraction(as_of, b.maturity_date, b.day_count)
            if tenor <= 0.25:
                continue

            r_rank = RATING_TO_RANK[b.rating]
            # Liquidity profile: lower ratings & older issues trade sparsely
            base_liquidity = max(1, int(round(12 - 1.05 * r_rank + rng.normal(0.0, 2.5))))
            if b.issuer in cold_issuers:
                trade_cnt = int(rng.integers(0, 3))
                days_stale = float(np.clip(rng.uniform(35.0, 110.0), 1.0, 150.0))
            else:
                trade_cnt = max(0, int(round(base_liquidity / staleness_mult)))
                days_stale = float(np.clip(rng.exponential(6.0 + 3.2 * r_rank) * staleness_mult, 0.5, 140.0))

            # Skip some illiquid monthly observations to reflect sparse trading
            observe_prob = 0.88 if trade_cnt >= 4 else 0.55
            if rng.random() > observe_prob and m < 18:
                continue

            lev = issuer_lev[b.issuer]
            base_bps = _RATING_BASE_BPS[b.rating] + BASE_SECTOR_PREMIUM_BPS[b.sector]
            term_premium = 14.0 * np.log1p(tenor) + 0.9 * (tenor ** 1.15)
            lev_premium = 8.5 * max(lev - 2.0, 0.0) * (1.0 + 0.12 * r_rank)
            illiq_premium = 0.38 * days_stale + 12.0 / np.sqrt(trade_cnt + 1.0)

            true_mean_bps = (base_bps + term_premium + lev_premium + issuer_latent[b.issuer]) * regime_spread_mult + illiq_premium

            # Heteroscedastic microstructure & fundamental uncertainty increases with rating risk, staleness, and vol
            noise_std = (
                4.5
                + 2.2 * r_rank
                + 0.22 * days_stale
                + 38.0 * vol * (1.0 + 0.15 * r_rank)
                + 10.0 / np.sqrt(trade_cnt + 1.0)
            )
            obs_spread_bps = float(max(10.0, true_mean_bps + rng.normal(0.0, noise_std)))

            rf = curve.zero_rate(tenor)
            obs_yield = rf + obs_spread_bps / 10000.0
            clean_px, _, _, _ = price_from_yield(b, as_of, obs_yield)
            bid_ask_bps = float(np.clip(3.0 + 1.5 * r_rank + 0.15 * days_stale + 25.0 * vol, 2.0, 180.0))

            observations.append(
                BondObservation(
                    bond=b,
                    as_of_date=as_of,
                    observed_spread_bps=obs_spread_bps,
                    observed_yield=obs_yield,
                    observed_clean_price=clean_px,
                    days_since_last_trade=days_stale,
                    trade_count_30d=trade_cnt,
                    bid_ask_proxy_bps=bid_ask_bps,
                    market_vol_regime=vol,
                    issuer_leverage=lev,
                    regime=regime,
                )
            )

    observations.sort(key=lambda o: (o.as_of_date, o.bond.isin))
    return observations
