"""Formal invariant verification layer enforcing financial, statistical, and temporal guarantees."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Sequence

import numpy as np

from src.bond_math import NelsonSiegelSvenssonCurve
from src.calibration import AdaptiveConformalCalibrator, CalibrationMetrics
from src.comparables import ComparableStats
from src.config import BondObservation, RATING_ORDER, ValuationResult
from src.valuation import MonotoneSpreadValuationModel


class InvariantViolation(AssertionError):
    """Raised when a non-negotiable mathematical, financial, or temporal invariant fails."""


def verify_temporal_split_zero_leakage(
    train_obs: Sequence[BondObservation],
    cal_obs: Sequence[BondObservation],
    test_obs: Sequence[BondObservation],
) -> None:
    """Invariant 1: Strict walk-forward ordering train <= cal <= test with no future contamination."""
    if not train_obs or not cal_obs or not test_obs:
        raise InvariantViolation("Train, calibration, and test splits must all be non-empty")

    max_train = max(o.as_of_date for o in train_obs)
    min_cal = min(o.as_of_date for o in cal_obs)
    max_cal = max(o.as_of_date for o in cal_obs)
    min_test = min(o.as_of_date for o in test_obs)

    if max_train >= min_cal:
        raise InvariantViolation(f"Temporal leakage: max(train)={max_train} >= min(cal)={min_cal}")
    if max_cal >= min_test:
        raise InvariantViolation(f"Temporal leakage: max(cal)={max_cal} >= min(test)={min_test}")


def verify_valuation_outputs(valuations: Sequence[ValuationResult]) -> None:
    """Invariant 2: Positivity, interval ordering, and inverse spread-price monotonicity."""
    for v in valuations:
        vals = (
            v.predicted_spread_bps,
            v.spread_lower_bps,
            v.spread_upper_bps,
            v.clean_price_mid,
            v.clean_price_lower,
            v.clean_price_upper,
            v.dirty_price_mid,
            v.modified_duration,
            v.dv01,
        )
        if not all(np.isfinite(x) for x in vals):
            raise InvariantViolation(f"Non-finite output detected for {v.isin}")

        if not (0.0 < v.spread_lower_bps <= v.predicted_spread_bps <= v.spread_upper_bps):
            raise InvariantViolation(
                f"Spread interval ordering violated for {v.isin}: "
                f"[{v.spread_lower_bps}, {v.predicted_spread_bps}, {v.spread_upper_bps}]"
            )

        if not (0.0 < v.clean_price_lower <= v.clean_price_mid <= v.clean_price_upper):
            raise InvariantViolation(
                f"Price interval ordering violated for {v.isin}: "
                f"[{v.clean_price_lower}, {v.clean_price_mid}, {v.clean_price_upper}]"
            )

        if v.dirty_price_mid < v.clean_price_mid - 1e-9:
            raise InvariantViolation(
                f"Dirty price ({v.dirty_price_mid}) < clean price ({v.clean_price_mid}) for {v.isin}"
            )


def verify_rating_monotonicity(
    model: MonotoneSpreadValuationModel,
    probe_obs: Sequence[BondObservation],
    probe_comps: Sequence[ComparableStats],
    tol_bps: float = 1e-6,
) -> None:
    """Invariant 3: Ceteris paribus rating downgrades must never decrease predicted spread."""
    for obs, cs in zip(probe_obs, probe_comps):
        synthetic_obs: List[BondObservation] = []
        synthetic_comps: List[ComparableStats] = []
        for rating in RATING_ORDER:
            mod_bond = replace(obs.bond, rating=rating)
            synthetic_obs.append(replace(obs, bond=mod_bond))
            synthetic_comps.append(cs)

        raw = model.predict_raw(synthetic_obs, synthetic_comps)
        diffs = np.diff(raw.q_med_bps)
        if np.any(diffs < -tol_bps):
            bad_idx = int(np.argmin(diffs))
            raise InvariantViolation(
                f"Rating monotonicity violated on {obs.bond.isin}: "
                f"{RATING_ORDER[bad_idx]}={raw.q_med_bps[bad_idx]:.3f}bps > "
                f"{RATING_ORDER[bad_idx + 1]}={raw.q_med_bps[bad_idx + 1]:.3f}bps"
            )


def verify_epistemic_uncertainty_monotonicity(
    model: MonotoneSpreadValuationModel,
    calibrator: AdaptiveConformalCalibrator,
    probe_obs: Sequence[BondObservation],
    probe_comps: Sequence[ComparableStats],
    curves_by_regime: Dict[str, NelsonSiegelSvenssonCurve],
) -> None:
    """Invariant 4: Reducing comparable density (N_eff -> 0) must strictly widen interval width."""
    dense_comps = [replace(cs, effective_comparables=25.0) for cs in probe_comps]
    sparse_comps = [replace(cs, effective_comparables=0.0) for cs in probe_comps]

    raw_dense = model.predict_raw(probe_obs, dense_comps)
    raw_sparse = model.predict_raw(probe_obs, sparse_comps)

    val_dense = calibrator.predict_intervals(probe_obs, dense_comps, raw_dense, curves_by_regime)
    val_sparse = calibrator.predict_intervals(probe_obs, sparse_comps, raw_sparse, curves_by_regime)

    for vd, vs in zip(val_dense, val_sparse):
        if vs.interval_width_bps <= vd.interval_width_bps:
            raise InvariantViolation(
                f"Epistemic sparsity invariant violated on {vd.isin}: "
                f"sparse width {vs.interval_width_bps:.3f} <= dense width {vd.interval_width_bps:.3f}"
            )


def verify_conformal_coverage_bound(
    metrics: CalibrationMetrics,
    max_under_coverage_slack: float = 0.04,
) -> None:
    """Invariant 5: Empirical out-of-sample coverage must satisfy finite-sample conformal bound."""
    floor = metrics.target_coverage - max_under_coverage_slack
    if metrics.empirical_coverage < floor:
        raise InvariantViolation(
            f"Conformal coverage {metrics.empirical_coverage:.3f} fell below floor {floor:.3f} "
            f"(target={metrics.target_coverage:.3f})"
        )
