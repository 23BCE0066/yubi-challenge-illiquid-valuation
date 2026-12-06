"""Vectorized market microstructure comparables engine with Kish effective sample size."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.bond_math import year_fraction
from src.config import BondObservation, RATING_TO_RANK, SECTORS


SECTOR_TO_IDX: Dict[str, int] = {s: i for i, s in enumerate(SECTORS)}


@dataclass(frozen=True)
class ComparableStats:
    """Local market microstructure context around a target bond."""

    comp_spread_bps: float
    comp_dispersion_bps: float
    effective_comparables: float  # Kish N_eff = (sum w)^2 / sum(w^2)
    mean_comp_age_days: float


class ComparablesIndex:
    """Fast vectorized comparable-trade lookup enforcing strict causal time ordering."""

    def __init__(
        self,
        observations: Sequence[BondObservation],
        half_life_days: float = 30.0,
        rating_scale: float = 1.5,
        tenor_scale: float = 2.0,
    ) -> None:
        if not observations:
            raise ValueError("ComparablesIndex requires at least one reference observation")
        self.half_life_days = half_life_days
        self.rating_scale = rating_scale
        self.tenor_scale = tenor_scale

        n = len(observations)
        self._dates_ordinal = np.empty(n, dtype=np.int64)
        self._ratings = np.empty(n, dtype=np.float64)
        self._sectors = np.empty(n, dtype=np.int64)
        self._tenors = np.empty(n, dtype=np.float64)
        self._spreads = np.empty(n, dtype=np.float64)
        self._isins: List[str] = []
        self._issuers: List[str] = []

        for i, obs in enumerate(observations):
            self._dates_ordinal[i] = obs.as_of_date.toordinal()
            self._ratings[i] = float(RATING_TO_RANK[obs.bond.rating])
            self._sectors[i] = SECTOR_TO_IDX.get(obs.bond.sector, -1)
            self._tenors[i] = year_fraction(obs.as_of_date, obs.bond.maturity_date, obs.bond.day_count)
            self._spreads[i] = obs.observed_spread_bps
            self._isins.append(obs.bond.isin)
            self._issuers.append(obs.bond.issuer)

        self._isins_arr = np.array(self._isins)
        self._issuers_arr = np.array(self._issuers)
        self._global_median = float(np.median(self._spreads))
        self._global_std = float(np.std(self._spreads)) if n > 1 else 25.0

    def query_batch(self, targets: Sequence[BondObservation]) -> List[ComparableStats]:
        """Compute strictly causal comparable spread statistics for a batch of targets."""
        results: List[ComparableStats] = []
        decay_lambda = np.log(2.0) / max(self.half_life_days, 1.0)

        for tgt in targets:
            t_ord = tgt.as_of_date.toordinal()
            age_days = t_ord - self._dates_ordinal
            # Strictly causal: only trades observed strictly before or on as_of_date, excluding exact same ISIN+date
            mask = (age_days >= 0) & ~((age_days == 0) & (self._isins_arr == tgt.bond.isin))
            if not np.any(mask):
                results.append(
                    ComparableStats(
                        comp_spread_bps=self._global_median,
                        comp_dispersion_bps=self._global_std,
                        effective_comparables=0.0,
                        mean_comp_age_days=180.0,
                    )
                )
                continue

            d_age = age_days[mask].astype(np.float64)
            r_diff = np.abs(self._ratings[mask] - RATING_TO_RANK[tgt.bond.rating])
            tgt_tenor = year_fraction(tgt.as_of_date, tgt.bond.maturity_date, tgt.bond.day_count)
            t_diff = np.abs(self._tenors[mask] - tgt_tenor)
            same_sector = (self._sectors[mask] == SECTOR_TO_IDX.get(tgt.bond.sector, -2)).astype(np.float64)
            same_issuer = (self._issuers_arr[mask] == tgt.bond.issuer).astype(np.float64)

            # Similarity kernel: exponential decay across time, rating distance, tenor distance + sector/issuer affinity
            w = np.exp(
                -decay_lambda * d_age
                - (r_diff / self.rating_scale) ** 2
                - (t_diff / self.tenor_scale) ** 2
            )
            w = w * (0.55 + 0.45 * same_sector) * (1.0 + 1.5 * same_issuer)

            w_sum = float(np.sum(w))
            if w_sum <= 1e-12:
                results.append(
                    ComparableStats(
                        comp_spread_bps=self._global_median,
                        comp_dispersion_bps=self._global_std,
                        effective_comparables=0.0,
                        mean_comp_age_days=180.0,
                    )
                )
                continue

            w_norm = w / w_sum
            spreads_m = self._spreads[mask]
            comp_mean = float(np.sum(w_norm * spreads_m))
            comp_var = float(np.sum(w_norm * (spreads_m - comp_mean) ** 2))
            n_eff = float((w_sum ** 2) / max(float(np.sum(w ** 2)), 1e-12))
            mean_age = float(np.sum(w_norm * d_age))

            results.append(
                ComparableStats(
                    comp_spread_bps=comp_mean,
                    comp_dispersion_bps=float(np.sqrt(max(comp_var, 1.0))),
                    effective_comparables=n_eff,
                    mean_comp_age_days=mean_age,
                )
            )
        return results
