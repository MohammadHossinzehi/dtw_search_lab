"""UCR suite style subsequence search under z-normalised DTW.

Find the subsequence of a long ``data`` stream that is closest to ``query``
after both are z-normalised, using the cascade from Rakthanmanon et al.,
"Searching and Mining Trillions of Time Series Subsequences under DTW" (2012):

1. LB_KimFL on the normalised end points, O(1);
2. LB_Keogh EQ: candidate against the query's envelope, O(n);
3. LB_Keogh EC: query against the candidate's envelope. The envelope of the
   whole stream is computed once; because z-normalisation is an increasing
   affine map, normalising that envelope gives a (slightly looser but valid)
   envelope of the normalised candidate;
4. early abandoning DTW, seeded with the suffix sums of whichever Keogh bound
   was tighter, so a partially filled DP matrix is abandoned as soon as the
   best case completion cannot beat the best so far.

Every stage is exact: the result is identical to a brute force scan, which is
what the tests check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from .bounds import envelope, keogh_contributions, suffix_bound
from .core import INF, dtw, resolve_window, znorm


@dataclass
class SearchResult:
    index: int
    distance: float  # accumulated squared cost, like ``dtw``
    stats: Dict[str, int] = field(default_factory=dict)

    @property
    def pruned_fraction(self) -> float:
        total = self.stats.get("candidates", 0)
        return 0.0 if total == 0 else 1.0 - self.stats.get("dtw_full", 0) / total


def rolling_mean_std(data: np.ndarray, n: int):
    """Mean and population std of every length-n window, via prefix sums.

    The stream is centred first so the prefix sums stay small and the
    E[x^2] - E[x]^2 formula does not lose precision.
    """
    d = np.asarray(data, dtype=float)
    d = d - d.mean()
    c1 = np.concatenate(([0.0], np.cumsum(d)))
    c2 = np.concatenate(([0.0], np.cumsum(d * d)))
    s1 = c1[n:] - c1[:-n]
    s2 = c2[n:] - c2[:-n]
    mean = s1 / n
    var = np.maximum(s2 / n - mean * mean, 0.0)
    return mean, np.sqrt(var), d


def subsequence_search(data, query, window=0.1, eps: float = 1e-12) -> SearchResult:
    data = np.asarray(data, dtype=float)
    q = znorm(np.asarray(query, dtype=float))
    n = len(q)
    if data.ndim != 1 or len(data) < n:
        raise ValueError("data must be a 1-D stream at least as long as the query")
    w = resolve_window(n, n, window)

    mean, std, centred = rolling_mean_std(data, n)
    qL, qU = envelope(q, w)
    dL, dU = envelope(centred, w)
    order = np.argsort(-np.abs(q))  # large |q| first: biggest early terms

    stats = {"candidates": 0, "pruned_kim": 0, "pruned_keogh_eq": 0,
             "pruned_keogh_ec": 0, "dtw_abandoned": 0, "dtw_full": 0}
    bsf = INF
    best = -1
    for start in range(len(data) - n + 1):
        stats["candidates"] += 1
        mu, sd = mean[start], std[start]
        if sd < eps:
            sd = 1.0  # constant window: normalises to all zeros, like znorm
            seg = np.zeros(n)
        else:
            seg = None

        a = 0.0 if seg is not None else (centred[start] - mu) / sd
        b = 0.0 if seg is not None else (centred[start + n - 1] - mu) / sd
        lb = (a - q[0]) ** 2 + ((b - q[-1]) ** 2 if n > 1 else 0.0)
        if lb >= bsf:
            stats["pruned_kim"] += 1
            continue

        if seg is None:
            seg = (centred[start:start + n] - mu) / sd
        eq = keogh_contributions(seg, qL, qU)
        lb_eq = eq[order].sum()
        if lb_eq >= bsf:
            stats["pruned_keogh_eq"] += 1
            continue

        if std[start] < eps:
            cL = cU = np.zeros(n)
        else:
            cL = (dL[start:start + n] - mu) / sd
            cU = (dU[start:start + n] - mu) / sd
        ec = keogh_contributions(q, cL, cU)
        lb_ec = ec.sum()
        if lb_ec >= bsf:
            stats["pruned_keogh_ec"] += 1
            continue

        # rows of ``dtw`` belong to its first argument, so pass the series the
        # per index bound was computed for as ``x``.
        if lb_eq >= lb_ec:
            d = dtw(seg, q, w, cutoff=bsf, cb=suffix_bound(eq))
        else:
            d = dtw(q, seg, w, cutoff=bsf, cb=suffix_bound(ec))
        if d == INF:
            stats["dtw_abandoned"] += 1
            continue
        stats["dtw_full"] += 1
        if d < bsf:
            bsf, best = d, start
    return SearchResult(best, bsf, stats)


def brute_force_search(data, query, window=0.1) -> SearchResult:
    """Reference scan: z-normalise every window and run full DTW."""
    data = np.asarray(data, dtype=float)
    q = znorm(np.asarray(query, dtype=float))
    n = len(q)
    w = resolve_window(n, n, window)
    best, bsf = -1, INF
    for start in range(len(data) - n + 1):
        d = dtw(znorm(data[start:start + n]), q, w)
        if d < bsf:
            bsf, best = d, start
    return SearchResult(best, bsf, {"candidates": len(data) - n + 1,
                                    "dtw_full": len(data) - n + 1})


def match_distance(result: SearchResult) -> float:
    return math.sqrt(result.distance)
