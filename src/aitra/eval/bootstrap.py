"""Percentile bootstrap for corpus metrics and paired gains (ADR-0003 section 7).

Per-unit statistics are an array of shape (n_units, k). A metric is a vectorized function from a
resampled array of shape (B, n_units, k) to shape (B,), so ratio-of-sums metrics such as micro F1
are recomputed on every resample rather than averaged per unit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

B_DEFAULT = 10_000
SEED_DEFAULT = 20261213
ALPHA = 0.05

Metric = Callable[[np.ndarray], np.ndarray]


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def micro_f1(tp: int, pred: int, gold: int) -> Metric:
    """Micro F1 from columns (tp, n_pred, n_gold)."""

    def f(x: np.ndarray) -> np.ndarray:
        s = x.sum(axis=-2)
        p = _safe_div(s[..., tp], s[..., pred])
        r = _safe_div(s[..., tp], s[..., gold])
        return _safe_div(2 * p * r, p + r)

    return f


def micro_precision(tp: int, pred: int) -> Metric:
    return lambda x: _safe_div(x.sum(axis=-2)[..., tp], x.sum(axis=-2)[..., pred])


def ratio(num: int, den: int) -> Metric:
    """Sum of column ``num`` over sum of column ``den`` (e.g. micro recall, per-person mean)."""
    return lambda x: _safe_div(x.sum(axis=-2)[..., num], x.sum(axis=-2)[..., den])


def mean(col: int) -> Metric:
    """Mean of a per-unit column (e.g. a 0/1 rate)."""
    return lambda x: x[..., col].mean(axis=-1)


def median(col: int) -> Metric:
    return lambda x: np.median(x[..., col], axis=-1)


def quantile(col: int, q: float) -> Metric:
    return lambda x: np.quantile(x[..., col], q, axis=-1)


@dataclass
class Interval:
    value: float
    ci_low: float
    ci_high: float
    n: int
    B: int
    seed: int

    def as_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _indices(n: int, B: int, seed: int) -> np.ndarray:
    if n == 0:
        raise ValueError("cannot bootstrap zero units")
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def bootstrap_ci(stats: np.ndarray, metric: Metric, B: int = B_DEFAULT, seed: int = SEED_DEFAULT,
                 alpha: float = ALPHA) -> Interval:
    """Point estimate and percentile CI of ``metric`` over units (rows of ``stats``)."""
    stats = np.asarray(stats, dtype=float)
    value = float(metric(stats[None])[0])
    boot = metric(stats[_indices(len(stats), B, seed)])
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return Interval(value, float(lo), float(hi), len(stats), B, seed)


def paired_gain_ci(stats_sys: np.ndarray, stats_base: np.ndarray, metric: Metric, B: int = B_DEFAULT,
                   seed: int = SEED_DEFAULT, alpha: float = ALPHA) -> Interval:
    """metric(system) - metric(baseline), both resampled with the same unit indices."""
    a = np.asarray(stats_sys, dtype=float)
    b = np.asarray(stats_base, dtype=float)
    if a.shape[0] != b.shape[0]:
        raise ValueError("paired bootstrap needs the same units for both systems")
    value = float(metric(a[None])[0] - metric(b[None])[0])
    idx = _indices(len(a), B, seed)
    boot = metric(a[idx]) - metric(b[idx])
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return Interval(value, float(lo), float(hi), len(a), B, seed)
