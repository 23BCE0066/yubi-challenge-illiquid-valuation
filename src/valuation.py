"""Two-stage Illiquid Spread Valuation: Hierarchical Credibility Prior + Monotone Quantile GBDT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression

from src.bond_math import year_fraction
from src.comparables import ComparableStats, SECTOR_TO_IDX
from src.config import BondObservation, RATING_ORDER, RATING_TO_RANK, SECTORS


# Monotonic constraints aligned with FEATURE_NAMES:
# rating_rank (+1), tenor_years (+1), days_since_last_trade (+1), inv_sqrt_trades (+1),
# market_vol_regime (+1), issuer_leverage (+1), bid_ask_proxy_bps (+1),
# comp_spread_bps (+1), comp_dispersion_bps (0), sector_idx (0)
FEATURE_NAMES: Tuple[str, ...] = (
    "rating_rank",
    "tenor_years",
    "days_since_last_trade",
    "inv_sqrt_trades",
    "market_vol_regime",
    "issuer_leverage",
    "bid_ask_proxy_bps",
    "comp_spread_bps",
    "comp_dispersion_bps",
    "sector_idx",
)

MONOTONIC_CONSTRAINTS: Tuple[int, ...] = (1, 1, 1, 1, 1, 1, 1, 1, 0, 0)


def extract_features(
    observations: Sequence[BondObservation],
    comp_stats: Sequence[ComparableStats],
) -> np.ndarray:
    """Build deterministic numeric feature matrix for valuation & quantile estimation."""
    n = len(observations)
    X = np.empty((n, len(FEATURE_NAMES)), dtype=np.float64)
    for i, (obs, cs) in enumerate(zip(observations, comp_stats)):
        tenor = year_fraction(obs.as_of_date, obs.bond.maturity_date, obs.bond.day_count)
        X[i, 0] = float(RATING_TO_RANK[obs.bond.rating])
        X[i, 1] = float(tenor)
        X[i, 2] = float(obs.days_since_last_trade)
        X[i, 3] = 1.0 / np.sqrt(max(obs.trade_count_30d, 0) + 1.0)
        X[i, 4] = float(obs.market_vol_regime)
        X[i, 5] = float(obs.issuer_leverage)
        X[i, 6] = float(obs.bid_ask_proxy_bps)
        X[i, 7] = float(cs.comp_spread_bps)
        X[i, 8] = float(cs.comp_dispersion_bps)
        X[i, 9] = float(SECTOR_TO_IDX.get(obs.bond.sector, 0))
    return X


class HierarchicalCredibilityPrior:
    """Bühlmann-Straub empirical Bayes shrinkage over Rating -> (Rating, Sector) -> Issuer."""

    def __init__(
        self,
        k_rating: float = 4.0,
        k_cell: float = 8.0,
        k_issuer: float = 5.0,
    ) -> None:
        self.k_rating = k_rating
        self.k_cell = k_cell
        self.k_issuer = k_issuer
        self.global_mean: float = 120.0
        self.rating_means: Dict[int, float] = {}
        self.cell_means: Dict[Tuple[int, str], float] = {}
        self.issuer_adjustments: Dict[str, float] = {}
        self._fitted = False

    def fit(self, observations: Sequence[BondObservation]) -> "HierarchicalCredibilityPrior":
        if not observations:
            raise ValueError("Cannot fit HierarchicalCredibilityPrior on empty observations")

        spreads = np.array([o.observed_spread_bps for o in observations], dtype=np.float64)
        self.global_mean = float(np.mean(spreads))

        # Level 1: Rating notch credibility shrinkage + PAVA monotonicity enforcement
        raw_rating_means: List[float] = []
        rating_weights: List[float] = []
        for r_idx, r_name in enumerate(RATING_ORDER):
            vals = [o.observed_spread_bps for o in observations if o.bond.rating == r_name]
            n_r = len(vals)
            z_r = n_r / (n_r + self.k_rating)
            mean_r = float(np.mean(vals)) if n_r > 0 else self.global_mean
            shrunk_r = z_r * mean_r + (1.0 - z_r) * self.global_mean
            raw_rating_means.append(shrunk_r)
            rating_weights.append(max(float(n_r), 1.0))

        iso = IsotonicRegression(increasing=True)
        mono_rating_means = iso.fit_transform(
            np.arange(len(RATING_ORDER), dtype=np.float64),
            np.array(raw_rating_means, dtype=np.float64),
            sample_weight=np.array(rating_weights, dtype=np.float64),
        )
        self.rating_means = {idx: float(mono_rating_means[idx]) for idx in range(len(RATING_ORDER))}

        # Level 2: (Rating, Sector) cell shrinkage + per-sector PAVA monotonicity across ratings
        for sector in SECTORS:
            raw_cell: List[float] = []
            cell_w: List[float] = []
            for r_idx, r_name in enumerate(RATING_ORDER):
                vals = [
                    o.observed_spread_bps
                    for o in observations
                    if o.bond.sector == sector and o.bond.rating == r_name
                ]
                n_rs = len(vals)
                z_rs = n_rs / (n_rs + self.k_cell)
                m_rs = float(np.mean(vals)) if n_rs > 0 else self.rating_means[r_idx]
                raw_cell.append(z_rs * m_rs + (1.0 - z_rs) * self.rating_means[r_idx])
                cell_w.append(max(float(n_rs), 0.5))

            iso_s = IsotonicRegression(increasing=True)
            mono_cell = iso_s.fit_transform(
                np.arange(len(RATING_ORDER), dtype=np.float64),
                np.array(raw_cell, dtype=np.float64),
                sample_weight=np.array(cell_w, dtype=np.float64),
            )
            for r_idx in range(len(RATING_ORDER)):
                self.cell_means[(r_idx, sector)] = float(mono_cell[r_idx])

        # Level 3: Issuer residual credibility adjustment (shrinks cold-start issuers to 0)
        issuer_resids: Dict[str, List[float]] = {}
        for o in observations:
            r_idx = RATING_TO_RANK[o.bond.rating]
            base = self.cell_means.get((r_idx, o.bond.sector), self.rating_means[r_idx])
            issuer_resids.setdefault(o.bond.issuer, []).append(o.observed_spread_bps - base)

        self.issuer_adjustments = {}
        for issuer, res_list in issuer_resids.items():
            n_i = len(res_list)
            z_i = n_i / (n_i + self.k_issuer)
            self.issuer_adjustments[issuer] = float(z_i * np.mean(res_list))

        self._fitted = True
        return self

    def predict(self, observations: Sequence[BondObservation]) -> np.ndarray:
        """Predict credibility-shrunk prior credit spread (bps) for each observation."""
        if not self._fitted:
            raise RuntimeError("HierarchicalCredibilityPrior must be fitted before predict()")

        out = np.empty(len(observations), dtype=np.float64)
        for i, obs in enumerate(observations):
            r_idx = RATING_TO_RANK[obs.bond.rating]
            base = self.cell_means.get((r_idx, obs.bond.sector), self.rating_means[r_idx])
            iss_adj = self.issuer_adjustments.get(obs.bond.issuer, 0.0)
            out[i] = max(5.0, base + iss_adj)
        return out


@dataclass
class RawQuantilePredictions:
    """Point and uncalibrated conditional quantile predictions (bps)."""

    prior_bps: np.ndarray
    q_low_bps: np.ndarray
    q_med_bps: np.ndarray
    q_high_bps: np.ndarray


class MonotoneSpreadValuationModel:
    """Two-stage Hierarchical Credibility + Monotonic Quantile GBDT spread model."""

    def __init__(
        self,
        alpha: float = 0.10,
        max_iter: int = 180,
        learning_rate: float = 0.06,
        max_leaf_nodes: int = 23,
        min_samples_leaf: int = 15,
        random_state: int = 42,
    ) -> None:
        if not (0.01 <= alpha <= 0.50):
            raise ValueError("alpha must lie in [0.01, 0.50]")
        self.alpha = alpha
        self.prior = HierarchicalCredibilityPrior()
        common_kwargs = dict(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=1.0,
            categorical_features=[9],
            monotonic_cst=list(MONOTONIC_CONSTRAINTS),
            random_state=random_state,
        )
        self.model_low = HistGradientBoostingRegressor(
            loss="quantile", quantile=alpha / 2.0, **common_kwargs
        )
        # Note: sklearn HistGradientBoostingRegressor(loss="quantile") recomputes leaf values
        # post-split without re-propagating monotonic_cst bounds; squared_error preserves
        # exact ceteris paribus monotonicity on the point estimator.
        self.model_med = HistGradientBoostingRegressor(
            loss="squared_error", **common_kwargs
        )
        self.model_high = HistGradientBoostingRegressor(
            loss="quantile", quantile=1.0 - alpha / 2.0, **common_kwargs
        )
        self._fitted = False

    def _compute_anchor(
        self,
        observations: Sequence[BondObservation],
        comp_stats: Sequence[ComparableStats],
    ) -> np.ndarray:
        """Blend credibility-shrunk structural prior with causal comparable-trade spread."""
        prior_preds = self.prior.predict(observations)
        comp_spreads = np.array([cs.comp_spread_bps for cs in comp_stats], dtype=np.float64)
        n_eff = np.array([max(cs.effective_comparables, 0.0) for cs in comp_stats], dtype=np.float64)
        # Credibility weight on local comparables (capped at 0.70 to preserve structural rating prior)
        w_comp = np.minimum(0.70, n_eff / (n_eff + 6.0))
        return (1.0 - w_comp) * prior_preds + w_comp * comp_spreads

    def fit(
        self,
        observations: Sequence[BondObservation],
        comp_stats: Sequence[ComparableStats],
    ) -> "MonotoneSpreadValuationModel":
        """Fit Stage-1 credibility prior and Stage-2 monotone residual quantile trees."""
        self.prior.fit(observations)
        anchor_preds = self._compute_anchor(observations, comp_stats)
        X = extract_features(observations, comp_stats)
        y = np.array([o.observed_spread_bps for o in observations], dtype=np.float64)
        residuals = y - anchor_preds

        self.model_low.fit(X, residuals)
        self.model_med.fit(X, residuals)
        self.model_high.fit(X, residuals)
        self._fitted = True
        return self

    def predict_raw(
        self,
        observations: Sequence[BondObservation],
        comp_stats: Sequence[ComparableStats],
    ) -> RawQuantilePredictions:
        """Predict point estimate and raw (uncalibrated) conditional quantiles in bps."""
        if not self._fitted:
            raise RuntimeError("MonotoneSpreadValuationModel must be fitted before predict_raw()")

        anchor_preds = self._compute_anchor(observations, comp_stats)
        X = extract_features(observations, comp_stats)

        raw_low = anchor_preds + self.model_low.predict(X)
        raw_med = anchor_preds + self.model_med.predict(X)
        raw_high = anchor_preds + self.model_high.predict(X)

        # Preserve exact monotonicity of q_med while enforcing q_low <= q_med <= q_high
        q_med = np.maximum(1.0, raw_med)
        q_low = np.maximum(1.0, np.minimum(raw_low, q_med))
        q_high = np.maximum(q_med, raw_high)

        return RawQuantilePredictions(
            prior_bps=anchor_preds,
            q_low_bps=q_low,
            q_med_bps=q_med,
            q_high_bps=q_high,
        )
