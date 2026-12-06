"""Performance benchmarking and 10x scalability profiler."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from src.bond_math import NelsonSiegelSvenssonCurve
from src.calibration import AdaptiveConformalCalibrator
from src.comparables import ComparablesIndex
from src.config import BondObservation
from src.valuation import MonotoneSpreadValuationModel


@dataclass(frozen=True)
class LatencyReport:
    """Latency percentiles and throughput summary."""

    n_items: int
    total_seconds: float
    throughput_bonds_per_sec: float
    p50_ms_per_batch_100: float
    p95_ms_per_batch_100: float
    p99_ms_per_batch_100: float


def run_latency_benchmark(
    model: MonotoneSpreadValuationModel,
    calibrator: AdaptiveConformalCalibrator,
    comp_index: ComparablesIndex,
    test_obs: Sequence[BondObservation],
    curves_by_regime: Dict[str, NelsonSiegelSvenssonCurve],
    target_scale_count: int = 2000,
    batch_size: int = 100,
) -> LatencyReport:
    """Measure end-to-end valuation + CQR + bond-pricing latency across scaled batches."""
    if not test_obs:
        raise ValueError("test_obs must be non-empty")

    # Tile test observations deterministically to reach target_scale_count (e.g., 10x batch load)
    reps = (target_scale_count + len(test_obs) - 1) // len(test_obs)
    scaled_obs: List[BondObservation] = (list(test_obs) * reps)[:target_scale_count]

    batch_latencies_ms: List[float] = []
    t_start = time.perf_counter()

    for idx in range(0, len(scaled_obs), batch_size):
        chunk = scaled_obs[idx : idx + batch_size]
        b0 = time.perf_counter()
        comps = comp_index.query_batch(chunk)
        raw = model.predict_raw(chunk, comps)
        _ = calibrator.predict_intervals(chunk, comps, raw, curves_by_regime)
        b1 = time.perf_counter()
        # Normalize to ms per 100 bonds
        batch_latencies_ms.append(((b1 - b0) * 1000.0) * (100.0 / len(chunk)))

    total_s = time.perf_counter() - t_start
    arr = np.array(batch_latencies_ms, dtype=np.float64)
    return LatencyReport(
        n_items=len(scaled_obs),
        total_seconds=float(total_s),
        throughput_bonds_per_sec=float(len(scaled_obs) / max(total_s, 1e-9)),
        p50_ms_per_batch_100=float(np.percentile(arr, 50)),
        p95_ms_per_batch_100=float(np.percentile(arr, 95)),
        p99_ms_per_batch_100=float(np.percentile(arr, 99)),
    )
