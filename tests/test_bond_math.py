"""Unit and numerical-parity tests for deterministic fixed-income math."""

from datetime import date

import pytest

from src.bond_math import (
    NelsonSiegelSvenssonCurve,
    generate_cashflow_schedule,
    price_from_yield,
    year_fraction,
    yield_from_clean_price,
)
from src.config import BondSpec, DayCountConvention


def _sample_bond(
    coupon: float = 0.08,
    freq: int = 2,
    conv: DayCountConvention = DayCountConvention.ACT_365,
) -> BondSpec:
    return BondSpec(
        isin="INE000000001",
        issuer="TEST_ISSUER",
        sector="PSU",
        rating="AAA",
        issue_date=date(2022, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=coupon,
        frequency=freq,
        face_value=100.0,
        day_count=conv,
    )


def test_day_count_conventions_and_leap_year() -> None:
    d1, d2 = date(2024, 1, 1), date(2025, 1, 1)  # 2024 is a leap year (366 days)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365) == pytest.approx(366.0 / 365.0)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == pytest.approx(366.0 / 360.0)
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT) == pytest.approx(1.0)
    assert year_fraction(date(2024, 1, 31), date(2024, 3, 31), DayCountConvention.THIRTY_360) == pytest.approx(60.0 / 360.0)


def test_par_bond_on_coupon_date_prices_at_100() -> None:
    bond = _sample_bond(coupon=0.08, freq=2, conv=DayCountConvention.THIRTY_360)
    settlement = date(2024, 1, 15)  # Exact semi-annual coupon date
    clean, dirty, mod_dur, dv01 = price_from_yield(bond, settlement, annual_yield=0.08)
    assert clean == pytest.approx(100.0, abs=1e-6)
    assert dirty == pytest.approx(100.0, abs=1e-6)
    assert 2.0 < mod_dur < 3.0
    assert dv01 > 0.0


@pytest.mark.parametrize("freq,coupon", [(2, 0.0825), (1, 0.075), (4, 0.091), (0, 0.0)])
def test_yield_price_round_trip_parity(freq: int, coupon: float) -> None:
    bond = _sample_bond(coupon=coupon, freq=freq, conv=DayCountConvention.ACT_365)
    settlement = date(2024, 6, 10)
    target_yield = 0.0937
    clean, dirty, _, _ = price_from_yield(bond, settlement, target_yield)
    solved_yield = yield_from_clean_price(bond, settlement, clean)
    assert solved_yield == pytest.approx(target_yield, abs=1e-8)
    assert dirty >= clean


def test_duration_and_dv01_match_finite_difference() -> None:
    bond = _sample_bond(coupon=0.085, freq=2)
    settlement = date(2024, 4, 1)
    y = 0.09
    eps = 1e-5
    _, dirty_mid, mod_dur, dv01 = price_from_yield(bond, settlement, y)
    _, dirty_up, _, _ = price_from_yield(bond, settlement, y + eps)
    _, dirty_dn, _, _ = price_from_yield(bond, settlement, y - eps)

    fd_mod_dur = -(dirty_up - dirty_dn) / (2.0 * eps * dirty_mid)
    fd_dv01 = -(dirty_up - dirty_dn) / (2.0 * eps) * 1e-4
    assert mod_dur == pytest.approx(fd_mod_dur, rel=1e-4)
    assert dv01 == pytest.approx(fd_dv01, rel=1e-4)


def test_nelson_siegel_svensson_positive_and_smooth() -> None:
    curve = NelsonSiegelSvenssonCurve()
    rates = [curve.zero_rate(t) for t in (0.25, 1.0, 3.0, 5.0, 10.0, 20.0)]
    assert all(0.01 < r < 0.20 for r in rates)


def test_invalid_bond_spec_raises() -> None:
    with pytest.raises(ValueError):
        BondSpec("INE1", "ISS", "PSU", "INVALID", date(2022, 1, 1), date(2026, 1, 1), 0.08)
    with pytest.raises(ValueError):
        BondSpec("INE1", "ISS", "PSU", "AAA", date(2026, 1, 1), date(2024, 1, 1), 0.08)
    with pytest.raises(ValueError):
        generate_cashflow_schedule(_sample_bond(), date(2027, 1, 15))
