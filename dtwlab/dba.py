"""DTW Barycenter Averaging (Petitjean, Ketterlin and Gancarski, 2011).

Averaging time series point by point blurs features that are not perfectly
aligned. DBA instead alternates two steps that each can only lower the total
within-group cost  sum_k dtw(average, s_k):

* assignment: align every series to the current average with DTW;
* update: replace every average point by the mean of the points aligned to it,
  which minimises the squared cost for those fixed alignments.

So the inertia sequence is non-increasing, a property the tests check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from .core import as_series, dtw


@dataclass
class DBAResult:
    average: np.ndarray
    inertia: List[float]  # total DTW cost after each iteration (index 0 = init)
    iterations: int


def medoid(series: Sequence, window=None) -> int:
    """Index of the series with the smallest total DTW cost to the others."""
    k = len(series)
    D = np.zeros((k, k))
    for a in range(k):
        for b in range(a + 1, k):
            D[a, b] = D[b, a] = dtw(series[a], series[b], window)
    return int(D.sum(axis=1).argmin())


def inertia(average, series: Sequence, window=None) -> float:
    return float(sum(dtw(average, s, window) for s in series))


def dba(series: Sequence, n_iter: int = 30, window=None, init=None, tol: float = 1e-9) -> DBAResult:
    data = [as_series(s) for s in series]
    if not data:
        raise ValueError("need at least one series")
    avg = as_series(init) if init is not None else data[medoid(data, window)].copy()
    history = [inertia(avg, data, window)]
    it = 0
    for it in range(1, n_iter + 1):
        sums = np.zeros_like(avg)
        counts = np.zeros(len(avg))
        for s in data:
            _, path = dtw(avg, s, window, return_path=True)
            for i, j in path:
                sums[i] += s[j]
                counts[i] += 1
        avg = sums / counts[:, None]
        history.append(inertia(avg, data, window))
        if history[-2] - history[-1] <= tol * max(1.0, history[-2]):
            break
    out = avg[:, 0] if avg.shape[1] == 1 else avg
    return DBAResult(out, history, it)
