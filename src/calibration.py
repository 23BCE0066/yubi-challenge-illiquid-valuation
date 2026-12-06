"""Liquidity- & Regime-Adaptive Conformalized Quantile Regression (CQR) + calibration diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.bond_math import NelsonSiegelSvenssonCurve, price_from_yield, year_fraction
from src.comparables import ComparableStats
from src.config import BondObservation, ValuationResult
from src.valuation import RawQuantilePredictions


def compute_epistemic_multiplier(
    observations: Sequence[BondObservation],
    comp_stats: Sequence[ComparableStats],
) -> np.ndarray:
    """Strictly positive multiplier capturing illiquidity, staleness, and volatility regime."""
    n = len(observations)
    mult = np.empty(n, dtype=np.float64)
    for i, (obs, cs) in enumerate(zip(observations, comp_stats)):
        neff_term = 0.90 / np.sqrt(max(cs.effective_comparables, 0.0) + 0.50)
        stale_term = 0.008 * max(obs.days_since_last_trade, 0.0)
        trade_term = 0.45 / np.sqrt(max(obs.trade_count_30d, 0) + 1.0)
        vol_term = 1.80 * max(obs.market_vol_regime, 0.0)
        mult[i] = 1.0 + neff_term + stale_term + trade_term + vol_term
    return mult


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile at level ceil((n+1)*(1-alpha))/n."""
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration set cannot be empty")
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    # method='higher' preserves exact finite-sample coverage guarantee
    return float(np.quantile(scores, q_level, method="higher"))


@dataclass(frozen=True)
class CalibrationMetrics:
    """Comprehensive out-of-sample point and interval calibration diagnostics."""

    n_samples: int
    target_coverage: float
    empirical_coverage: float
    raw_quantile_coverage: float
    mae_bps: float
    rmse_bps: float
    median_width_bps: float
    raw_median_width_bps: float
    winkler_score_bps: float
    raw_winkler_score_bps: float
    mean_pinball_loss_bps: float
    coverage_by_liquidity: Dict[str, float]
    coverage_by_regime: Dict[str, float]
    width_by_liquidity: Dict[str, float]


def winkler_score(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    """Proper scoring rule rewarding sharp intervals that cover y."""
    width = upper - lower
    below_pen = (2.0 / alpha) * np.maximum(lower - y, 0.0)
    above_pen = (2.0 / alpha) * np.maximum(y - upper, 0.0)
    return float(np.mean(width + below_pen + above_pen))


def pinball_loss(y: np.ndarray, q_pred: np.ndarray, tau: float) -> float:
    """Asymmetric quantile loss at quantile level tau."""
    diff = y - q_pred
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


class AdaptiveConformalCalibrator:
    """Liquidity- & Regime-Adaptive Conformalizer with Online ACI (Gibbs & Candes, 2021)."""

    def __init__(
        self,
        alpha: float = 0.10,
        min_halfwidth_bps: float = 6.0,
        aci_step_size: float = 0.05,
        rolling_window: int = 350,
    ) -> None:
        if not (0.01 <= alpha <= 0.50):
            raise ValueError("alpha must lie in [0.01, 0.50]")
        self.alpha = alpha
        self.min_halfwidth_bps = min_halfwidth_bps
        self.aci_step_size = aci_step_size
        self.rolling_window = rolling_window
        self.global_gamma: float = 1.0
        self.vol_threshold: float = 0.18
        self.gamma_low_vol: float = 1.0
        self.gamma_high_vol: float = 1.0
        self._score_buffer: List[float] = []
        self._vol_buffer: List[float] = []
        self._alpha_t: float = alpha
        self._calibrated = False

    def _directional_scales(
        self,
        observations: Sequence[BondObservation],
        comp_stats: Sequence[ComparableStats],
        raw: RawQuantilePredictions,
    ) -> Tuple[np.ndarray, np.ndarray]:
        mult = compute_epistemic_multiplier(observations, comp_stats)
        r_low = np.maximum(raw.q_med_bps - raw.q_low_bps, self.min_halfwidth_bps) * mult
        r_high = np.maximum(raw.q_high_bps - raw.q_med_bps, self.min_halfwidth_bps) * mult
        return r_low, r_high

    def fit(
        self,
        observations: Sequence[BondObservation],
        comp_stats: Sequence[ComparableStats],
        raw: RawQuantilePredictions,
    ) -> "AdaptiveConformalCalibrator":
        """Calibrate normalized asymmetric conformal multipliers on strictly held-out calibration window."""
        y = np.array([o.observed_spread_bps for o in observations], dtype=np.float64)
        vols = np.array([o.market_vol_regime for o in observations], dtype=np.float64)
        r_low, r_high = self._directional_scales(observations, comp_stats, raw)

        scores = np.maximum(
            (raw.q_med_bps - y) / r_low,
            (y - raw.q_med_bps) / r_high,
        )

        self._score_buffer = list(scores[-self.rolling_window :])
        self._vol_buffer = list(vols[-self.rolling_window :])
        self._alpha_t = self.alpha
        self.vol_threshold = float(np.median(vols))
        self._recompute_gammas()
        self._calibrated = True
        return self

    def _recompute_gammas(self) -> None:
        scores = np.array(self._score_buffer, dtype=np.float64)
        vols = np.array(self._vol_buffer, dtype=np.float64)
        self.global_gamma = max(_conformal_quantile(scores, self._alpha_t), 0.25)

        low_mask = vols <= self.vol_threshold
        high_mask = vols > self.vol_threshold
        if int(np.sum(low_mask)) >= 30 and int(np.sum(high_mask)) >= 30:
            self.gamma_low_vol = max(_conformal_quantile(scores[low_mask], self._alpha_t), 0.25)
            self.gamma_high_vol = max(_conformal_quantile(scores[high_mask], self._alpha_t), self.global_gamma)
        else:
            self.gamma_low_vol = self.global_gamma
            self.gamma_high_vol = self.global_gamma

    def predict_intervals(
        self,
        observations: Sequence[BondObservation],
        comp_stats: Sequence[ComparableStats],
        raw: RawQuantilePredictions,
        curves_by_regime: Dict[str, NelsonSiegelSvenssonCurve],
    ) -> List[ValuationResult]:
        """Produce calibrated spread & exact bond-price uncertainty intervals."""
        if not self._calibrated:
            raise RuntimeError("AdaptiveConformalCalibrator must be fitted before predict_intervals()")

        r_low, r_high = self._directional_scales(observations, comp_stats, raw)
        results: List[ValuationResult] = []

        for i, (obs, cs) in enumerate(zip(observations, comp_stats)):
            gamma = self.gamma_high_vol if obs.market_vol_regime > self.vol_threshold else self.gamma_low_vol
            s_mid = float(raw.q_med_bps[i])
            s_low = float(max(1.0, s_mid - gamma * r_low[i]))
            s_high = float(max(s_mid, s_mid + gamma * r_high[i]))

            tenor = year_fraction(obs.as_of_date, obs.bond.maturity_date, obs.bond.day_count)
            curve = curves_by_regime[obs.regime]
            rf = curve.zero_rate(tenor)

            y_mid = rf + s_mid / 10000.0
            y_low = rf + s_low / 10000.0
            y_high = rf + s_high / 10000.0

            clean_mid, dirty_mid, mod_dur, dv01 = price_from_yield(obs.bond, obs.as_of_date, y_mid)
            clean_lower, _, _, _ = price_from_yield(obs.bond, obs.as_of_date, y_high)
            clean_upper, _, _, _ = price_from_yield(obs.bond, obs.as_of_date, y_low)

            results.append(
                ValuationResult(
                    isin=obs.bond.isin,
                    as_of_date=obs.as_of_date,
                    rating=obs.bond.rating,
                    sector=obs.bond.sector,
                    tenor_years=float(tenor),
                    risk_free_yield=float(rf),
                    predicted_spread_bps=s_mid,
                    spread_lower_bps=s_low,
                    spread_upper_bps=s_high,
                    interval_width_bps=float(s_high - s_low),
                    predicted_yield=float(y_mid),
                    clean_price_mid=float(clean_mid),
                    clean_price_lower=float(clean_lower),
                    clean_price_upper=float(clean_upper),
                    dirty_price_mid=float(dirty_mid),
                    modified_duration=float(mod_dur),
                    dv01=float(dv01),
                    effective_comparables=float(cs.effective_comparables),
                    uncertainty_scale_bps=float(0.5 * gamma * (r_low[i] + r_high[i])),
                    alpha=self.alpha,
                )
            )
        return results

    def predict_walk_forward_online(
        self,
        observations: Sequence[BondObservation],
        comp_stats: Sequence[ComparableStats],
        raw: RawQuantilePredictions,
        curves_by_regime: Dict[str, NelsonSiegelSvenssonCurve],
    ) -> List[ValuationResult]:
        """Strictly causal date-by-date ACI: predict date t before observing t's spreads, then update."""
        if not self._calibrated:
            raise RuntimeError("AdaptiveConformalCalibrator must be fitted before predict_walk_forward_online()")

        r_low_all, r_high_all = self._directional_scales(observations, comp_stats, raw)
        # Group indices by sorted as_of_date
        by_date: Dict[object, List[int]] = {}
        for idx, obs in enumerate(observations):
            by_date.setdefault(obs.as_of_date, []).append(idx)

        ordered_results: List[ValuationResult | None] = [None] * len(observations)

        for d in sorted(by_date.keys()):
            idxs = by_date[d]
            sub_obs = [observations[k] for k in idxs]
            sub_comps = [comp_stats[k] for k in idxs]
            sub_raw = RawQuantilePredictions(
                prior_bps=raw.prior_bps[idxs],
                q_low_bps=raw.q_low_bps[idxs],
                q_med_bps=raw.q_med_bps[idxs],
                q_high_bps=raw.q_high_bps[idxs],
            )
            preds = self.predict_intervals(sub_obs, sub_comps, sub_raw, curves_by_regime)
            for k, val_res in zip(idxs, preds):
                ordered_results[k] = val_res

            # After date d settles, observe realized errors and update ACI state causally for d+1
            errs = []
            for k, val_res in zip(idxs, preds):
                y_true = observations[k].observed_spread_bps
                err = 1.0 if (y_true < val_res.spread_lower_bps or y_true > val_res.spread_upper_bps) else 0.0
                errs.append(err)
                score = max(
                    (raw.q_med_bps[k] - y_true) / r_low_all[k],
                    (y_true - raw.q_med_bps[k]) / r_high_all[k],
                )
                self._score_buffer.append(float(score))
                self._vol_buffer.append(float(observations[k].market_vol_regime))

            self._score_buffer = self._score_buffer[-self.rolling_window :]
            self._vol_buffer = self._vol_buffer[-self.rolling_window :]
            mean_err = float(np.mean(errs))
            self._alpha_t = float(np.clip(self._alpha_t + self.aci_step_size * (self.alpha - mean_err), 0.005, 0.50))
            self._recompute_gammas()

        return [r for r in ordered_results if r is not None]


def evaluate_calibration(
    observations: Sequence[BondObservation],
    valuations: Sequence[ValuationResult],
    raw: RawQuantilePredictions,
    alpha: float,
) -> CalibrationMetrics:
    """Compute rigorous statistical & domain calibration metrics on out-of-sample data."""
    y = np.array([o.observed_spread_bps for o in observations], dtype=np.float64)
    s_mid = np.array([v.predicted_spread_bps for v in valuations], dtype=np.float64)
    s_low = np.array([v.spread_lower_bps for v in valuations], dtype=np.float64)
    s_high = np.array([v.spread_upper_bps for v in valuations], dtype=np.float64)

    covered = (y >= s_low) & (y <= s_high)
    raw_covered = (y >= raw.q_low_bps) & (y <= raw.q_high_bps)

    trades = np.array([o.trade_count_30d for o in observations], dtype=np.int64)
    liq_buckets = np.where(trades >= 6, "LIQUID (>=6 trades)", np.where(trades >= 2, "SEMI_ILLIQUID (2-5)", "ILLIQUID (0-1)"))

    cov_by_liq: Dict[str, float] = {}
    width_by_liq: Dict[str, float] = {}
    for b in ("LIQUID (>=6 trades)", "SEMI_ILLIQUID (2-5)", "ILLIQUID (0-1)"):
        m = liq_buckets == b
        if np.any(m):
            cov_by_liq[b] = float(np.mean(covered[m]))
            width_by_liq[b] = float(np.median((s_high - s_low)[m]))

    regimes = np.array([o.regime for o in observations])
    cov_by_regime: Dict[str, float] = {}
    for reg in np.unique(regimes):
        m = regimes == reg
        cov_by_regime[str(reg)] = float(np.mean(covered[m]))

    mean_pb = 0.5 * (
        pinball_loss(y, s_low, alpha / 2.0) + pinball_loss(y, s_high, 1.0 - alpha / 2.0)
    )

    return CalibrationMetrics(
        n_samples=len(observations),
        target_coverage=1.0 - alpha,
        empirical_coverage=float(np.mean(covered)),
        raw_quantile_coverage=float(np.mean(raw_covered)),
        mae_bps=float(np.mean(np.abs(y - s_mid))),
        rmse_bps=float(np.sqrt(np.mean((y - s_mid) ** 2))),
        median_width_bps=float(np.median(s_high - s_low)),
        raw_median_width_bps=float(np.median(raw.q_high_bps - raw.q_low_bps)),
        winkler_score_bps=winkler_score(y, s_low, s_high, alpha),
        raw_winkler_score_bps=winkler_score(y, raw.q_low_bps, raw.q_high_bps, alpha),
        mean_pinball_loss_bps=mean_pb,
        coverage_by_liquidity=cov_by_liq,
        coverage_by_regime=cov_by_regime,
        width_by_liquidity=width_by_liq,
    )
