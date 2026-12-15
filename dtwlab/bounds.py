"""Lower bounds for DTW on univariate series.

Every bound here satisfies ``bound(x, y, w) <= dtw(x, y, w)`` for equal length
series (LB_Kim works for any lengths). The test suite checks this property on
thousands of random pairs, including adversarial ones with plateaus and ties.
"""

from __future__ import annotations

from collections import deque
from typing import Optional, Tuple

import numpy as np

from .core import resolve_window


def _univariate(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]
    if a.ndim != 1:
        raise ValueError("lower bounds are defined here for univariate series")
    return a


def envelope(y, w: int) -> Tuple[np.ndarray, np.ndarray]:
    """Lower and upper envelopes ``L[i] = min y[i-w..i+w]``, ``U`` likewise.

    Lemire's streaming min/max algorithm with two monotone deques: every index
    enters and leaves each deque at most once, so the cost is O(n) regardless
    of ``w``.
    """
    y = _univariate(y)
    n = len(y)
    w = int(w)
    L = np.empty(n)
    U = np.empty(n)
    maxq: deque = deque()
    minq: deque = deque()
    # index ``k`` of y enters the window when we are about to emit position k - w
    for k in range(n + w):
        if k < n:
            while maxq and y[maxq[-1]] <= y[k]:
                maxq.pop()
            maxq.append(k)
            while minq and y[minq[-1]] >= y[k]:
                minq.pop()
            minq.append(k)
        i = k - w
        if i < 0:
            continue
        while maxq[0] < i - w:
            maxq.popleft()
        while minq[0] < i - w:
            minq.popleft()
        U[i] = y[maxq[0]]
        L[i] = y[minq[0]]
    return L, U


def envelope_naive(y, w: int) -> Tuple[np.ndarray, np.ndarray]:
    """O(n w) reference implementation used as a test oracle."""
    y = _univariate(y)
    n = len(y)
    L = np.array([y[max(0, i - w): i + w + 1].min() for i in range(n)])
    U = np.array([y[max(0, i - w): i + w + 1].max() for i in range(n)])
    return L, U


def lb_kim(x, y) -> float:
    """LB_KimFL: the first and last cells lie on every warping path."""
    x, y = _univariate(x), _univariate(y)
    first = (x[0] - y[0]) ** 2
    if len(x) == 1 and len(y) == 1:
        return float(first)
    return float(first + (x[-1] - y[-1]) ** 2)


def keogh_contributions(x, L: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Per index LB_Keogh terms: squared distance from x[i] to [L[i], U[i]]."""
    x = _univariate(x)
    above = np.where(x > U, x - U, 0.0)
    below = np.where(x < L, L - x, 0.0)
    return above * above + below * below


def lb_keogh(x, y, window=None, env: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> float:
    """LB_Keogh(x, y): distance from x to the envelope of y.

    Valid because every warping path visits each row i of x at least once,
    always at a column j with |i - j| <= w where y[j] lies inside [L_i, U_i].
    """
    x, y = _univariate(x), _univariate(y)
    if len(x) != len(y):
        raise ValueError("LB_Keogh needs equal length series")
    w = resolve_window(len(x), len(y), window)
    L, U = env if env is not None else envelope(y, w)
    return float(keogh_contributions(x, L, U).sum())


def lb_improved(x, y, window=None) -> float:
    """LB_Improved (Lemire 2009), never looser than LB_Keogh.

    First pass: LB_Keogh(x, y). Then project x onto y's envelope,
    H = clip(x, L, U), and add the distance from y to H's envelope. The second
    term accounts for the cost of the points of y that the path must still
    reach, which LB_Keogh ignores.
    """
    x, y = _univariate(x), _univariate(y)
    if len(x) != len(y):
        raise ValueError("LB_Improved needs equal length series")
    w = resolve_window(len(x), len(y), window)
    L, U = envelope(y, w)
    first = keogh_contributions(x, L, U).sum()
    H = np.clip(x, L, U)
    LH, UH = envelope(H, w)
    return float(first + keogh_contributions(y, LH, UH).sum())


def suffix_bound(contrib: np.ndarray) -> np.ndarray:
    """cb[k] = sum(contrib[k:]), the remaining-rows bound used by ``dtw``."""
    return np.cumsum(np.asarray(contrib, dtype=float)[::-1])[::-1]
