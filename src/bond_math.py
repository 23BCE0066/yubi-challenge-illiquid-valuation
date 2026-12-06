"""Deterministic fixed-income math: day-count fractions, Nelson-Siegel-Svensson curve, pricing, and risk."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from typing import List, Tuple

import numpy as np
from scipy.optimize import brentq

from src.config import BondSpec, DayCountConvention


def _add_months(d: date, months: int) -> date:
    """Advance date by integer months, clamping day to month-end."""
    total_months = d.month - 1 + months
    year = d.year + total_months // 12
    month = total_months % 12 + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(d.day, last_day))


def year_fraction(start: date, end: date, convention: DayCountConvention) -> float:
    """Compute exact year fraction between two dates under the specified convention."""
    if end < start:
        raise ValueError(f"end date {end} precedes start date {start}")
    if end == start:
        return 0.0

    if convention == DayCountConvention.ACT_365:
        return (end - start).days / 365.0
    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0
    if convention == DayCountConvention.THIRTY_360:
        d1 = min(start.day, 30)
        d2 = 30 if (end.day == 31 and d1 == 30) else end.day
        days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
        return days / 360.0
    if convention == DayCountConvention.ACT_ACT:
        # ISDA Actual/Actual split across calendar years
        if start.year == end.year:
            denom = 366.0 if calendar.isleap(start.year) else 365.0
            return (end - start).days / denom
        total = 0.0
        for yr in range(start.year, end.year + 1):
            yr_start = start if yr == start.year else date(yr, 1, 1)
            yr_end = end if yr == end.year else date(yr + 1, 1, 1)
            denom = 366.0 if calendar.isleap(yr) else 365.0
            total += (yr_end - yr_start).days / denom
        return total
    raise ValueError(f"Unsupported convention: {convention}")


@dataclass(frozen=True)
class NelsonSiegelSvenssonCurve:
    """Smooth parametric sovereign/risk-free zero-rate curve."""

    beta0: float = 0.0715  # long-term level (~7.15% INR G-Sec)
    beta1: float = -0.0085  # short-end slope
    beta2: float = 0.0040   # medium-term curvature
    beta3: float = 0.0015   # second hump
    tau1: float = 1.8
    tau2: float = 5.5

    def zero_rate(self, tenor_years: float) -> float:
        """Continuously compounded zero yield at tenor t > 0."""
        t = max(float(tenor_years), 1e-4)
        x1 = t / self.tau1
        x2 = t / self.tau2
        f1 = (1.0 - np.exp(-x1)) / x1
        f2 = f1 - np.exp(-x1)
        f3 = (1.0 - np.exp(-x2)) / x2 - np.exp(-x2)
        rate = self.beta0 + self.beta1 * f1 + self.beta2 * f2 + self.beta3 * f3
        return float(max(rate, 0.005))


def generate_cashflow_schedule(bond: BondSpec, settlement: date) -> Tuple[List[date], List[float], float]:
    """Generate remaining future cash-flow dates, amounts, and accrued interest."""
    if settlement >= bond.maturity_date:
        raise ValueError("Settlement date must be strictly before maturity date")

    if bond.frequency == 0 or bond.coupon_rate == 0.0:
        return [bond.maturity_date], [bond.face_value], 0.0

    step_months = 12 // bond.frequency
    # Build schedule backward from maturity to preserve regular coupon dates
    dates_rev: List[date] = []
    cur = bond.maturity_date
    idx = 0
    while cur > bond.issue_date:
        dates_rev.append(cur)
        idx += 1
        cur = _add_months(bond.maturity_date, -idx * step_months)

    full_dates = [bond.issue_date] + list(reversed(dates_rev))
    # Find previous coupon date <= settlement < next coupon date
    prev_cpn = bond.issue_date
    future_dates: List[date] = []
    for d in full_dates[1:]:
        if d <= settlement:
            prev_cpn = d
        else:
            future_dates.append(d)

    coupon_amt = bond.face_value * bond.coupon_rate / bond.frequency
    amounts = [coupon_amt] * len(future_dates)
    amounts[-1] += bond.face_value

    next_cpn = future_dates[0]
    period_yf = max(year_fraction(prev_cpn, next_cpn, bond.day_count), 1e-9)
    accrued_yf = year_fraction(prev_cpn, settlement, bond.day_count)
    accrued_interest = coupon_amt * (accrued_yf / period_yf)
    return future_dates, amounts, float(accrued_interest)


def price_from_yield(
    bond: BondSpec,
    settlement: date,
    annual_yield: float,
) -> Tuple[float, float, float, float]:
    """Return (clean_price, dirty_price, modified_duration, dv01) for given annual yield."""
    future_dates, amounts, accrued = generate_cashflow_schedule(bond, settlement)
    freq = bond.frequency if bond.frequency > 0 else 2
    # Guard against unphysical yield <= -freq
    y = max(float(annual_yield), -freq + 1e-4)

    dirty = 0.0
    weighted_t = 0.0
    for cf_date, cf_amt in zip(future_dates, amounts):
        t = year_fraction(settlement, cf_date, bond.day_count)
        df = (1.0 + y / freq) ** (-freq * t)
        pv = cf_amt * df
        dirty += pv
        weighted_t += t * pv

    clean = dirty - accrued
    macaulay_dur = weighted_t / dirty if dirty > 0 else 0.0
    mod_dur = macaulay_dur / (1.0 + y / freq)
    dv01 = dirty * mod_dur * 1e-4  # price change per 1 bp
    return float(clean), float(dirty), float(mod_dur), float(dv01)


def yield_from_clean_price(bond: BondSpec, settlement: date, clean_price: float) -> float:
    """Invert clean price to annual yield via bracketed Brent root-finding."""
    if clean_price <= 0.0:
        raise ValueError("clean_price must be positive")

    def residual(y: float) -> float:
        c_px, _, _, _ = price_from_yield(bond, settlement, y)
        return c_px - clean_price

    return float(brentq(residual, -0.02, 1.50, xtol=1e-10, maxiter=200))
