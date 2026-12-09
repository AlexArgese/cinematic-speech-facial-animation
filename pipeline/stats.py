"""Cluster bootstrap for sequence-level metrics.

Several predictions share one ground-truth recording (one per conditioning
subject), so recordings, not predictions, are resampled.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class Interval:
    estimate: float
    low: float
    high: float
    n_clusters: int


def cluster_bootstrap(
    rows: dict[str, np.ndarray],
    clusters,
    statistic: Callable[[dict[str, np.ndarray]], float],
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Interval:
    clusters = np.asarray(clusters)
    labels, inverse = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(labels))]
    estimate = float(statistic(rows))
    if len(labels) < 2:
        return Interval(estimate, float("nan"), float("nan"), len(labels))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        picked = rng.integers(0, len(labels), len(labels))
        index = np.concatenate([members[k] for k in picked])
        draws[b] = statistic({key: value[index] for key, value in rows.items()})
    alpha = (1 - level) / 2
    low, high = np.nanquantile(draws, [alpha, 1 - alpha])
    return Interval(estimate, float(low), float(high), len(labels))


def mean_of(column: str) -> Callable[[dict[str, np.ndarray]], float]:
    return lambda rows: float(np.nanmean(rows[column]))


def percent_change(pred_column: str, gt_column: str) -> Callable[[dict[str, np.ndarray]], float]:
    """100 * (sum pred / sum gt - 1): ratio of means, robust to near-zero sequences."""
    return lambda rows: float(100 * (rows[pred_column].sum() / rows[gt_column].sum() - 1))


def difference(first, second) -> Callable[[dict[str, np.ndarray]], float]:
    return lambda rows: first(rows) - second(rows)
