"""Domain configuration, schemas, and fixed-income constants."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Dict, Tuple


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    ACT_365 = "ACT/365"
    ACT_360 = "ACT/360"
    ACT_ACT = "ACT/ACT"
    THIRTY_360 = "30/360"


RATING_ORDER: Tuple[str, ...] = (
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "A-",
    "BBB+",
    "BBB",
    "BBB-",
)

RATING_TO_RANK: Dict[str, int] = {r: idx for idx, r in enumerate(RATING_ORDER)}

# Structural credit-spread priors in basis points (used only as weak fallback prior / simulator anchor)
BASE_SECTOR_PREMIUM_BPS: Dict[str, float] = {
    "PSU": 0.0,
    "BANKING": 12.0,
    "INFRA": 22.0,
    "MANUFACTURING": 28.0,
    "NBFC": 42.0,
    "REAL_ESTATE": 68.0,
}

SECTORS: Tuple[str, ...] = tuple(BASE_SECTOR_PREMIUM_BPS.keys())


@dataclass(frozen=True)
class BondSpec:
    """Immutable fixed-rate corporate bond term-sheet specification."""

    isin: str
    issuer: str
    sector: str
    rating: str
    issue_date: date
    maturity_date: date
    coupon_rate: float  # annual decimal, e.g. 0.0825 for 8.25%
    frequency: int = 2  # payments per year: 1 (annual), 2 (semi-annual), 4 (quarterly), 0 (zero-coupon)
    face_value: float = 100.0
    day_count: DayCountConvention = DayCountConvention.ACT_365

    def __post_init__(self) -> None:
        if self.rating not in RATING_TO_RANK:
            raise ValueError(f"Unsupported credit rating: {self.rating}")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.coupon_rate < 0.0:
            raise ValueError("coupon_rate must be non-negative")
        if self.frequency not in (0, 1, 2, 4, 12):
            raise ValueError(f"Unsupported coupon frequency: {self.frequency}")
        if self.face_value <= 0.0:
            raise ValueError("face_value must be positive")


@dataclass(frozen=True)
class BondObservation:
    """Observed bond quote/trade record with microstructure and liquidity features."""

    bond: BondSpec
    as_of_date: date
    observed_spread_bps: float  # credit spread over sovereign curve in bps
    observed_yield: float       # annualized yield (decimal)
    observed_clean_price: float
    days_since_last_trade: float
    trade_count_30d: int
    bid_ask_proxy_bps: float
    market_vol_regime: float    # annualized benchmark vol proxy (e.g. 0.08 - 0.35)
    issuer_leverage: float      # Debt / EBITDA proxy
    regime: str = "NORMAL"


@dataclass(frozen=True)
class ValuationResult:
    """Point valuation and calibrated uncertainty output for one illiquid bond."""

    isin: str
    as_of_date: date
    rating: str
    sector: str
    tenor_years: float
    risk_free_yield: float
    predicted_spread_bps: float
    spread_lower_bps: float
    spread_upper_bps: float
    interval_width_bps: float
    predicted_yield: float
    clean_price_mid: float
    clean_price_lower: float
    clean_price_upper: float
    dirty_price_mid: float
    modified_duration: float
    dv01: float
    effective_comparables: float
    uncertainty_scale_bps: float
    alpha: float
