"""Exact dynamic time warping.

Conventions used across the package:

* Series are 1-D arrays of shape (n,) or multivariate arrays of shape (n, d).
* The local cost is the squared Euclidean distance between two points, and
  ``dtw`` returns the *accumulated squared cost* (no final square root), the
  same convention the UCR suite uses. ``dtw_distance`` takes the root.
* A warping window ``w`` is a Sakoe-Chiba band ``|i - j| <= w``. It may be an
  integer number of samples or a float in (0, 1) meaning a fraction of the
  longer series. For series of unequal length the band is widened to
  ``|n - m|`` so that a warping path always exists.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

INF = math.inf


def as_series(x) -> np.ndarray:
    """Return ``x`` as a float array of shape (n, d)."""
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] == 0:
        raise ValueError("a series must be a non-empty 1-D or 2-D array")
    if not np.all(np.isfinite(a)):
        raise ValueError("series contains NaN or infinite values")
    return a


def resolve_window(n: int, m: int, window) -> int:
    """Translate a user window specification into a band half width."""
    longest = max(n, m)
    if window is None:
        w = longest
    elif isinstance(window, float) and 0.0 < window < 1.0:
        w = int(math.ceil(window * longest))
    else:
        w = int(window)
        if w < 0:
            raise ValueError("window must be non-negative")
    return max(w, abs(n - m))


def cost_matrix(x, y) -> np.ndarray:
    """Full matrix of squared Euclidean local costs."""
    X, Y = as_series(x), as_series(y)
    return ((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=-1)


def dtw(
    x,
    y,
    window=None,
    cutoff: float = INF,
    cb: Optional[Sequence[float]] = None,
    return_path: bool = False,
):
    """Accumulated squared cost of the optimal warping path.

    Parameters
    ----------
    window:
        Sakoe-Chiba half width (see module docstring). ``None`` = unconstrained.
    cutoff:
        Early abandoning threshold. As soon as every cell of a row (plus the
        remaining lower bound ``cb``) reaches ``cutoff`` the function returns
        ``inf``. The true value is returned whenever it is below ``cutoff``.
    cb:
        Optional suffix lower bounds indexed by the rows of ``x``: ``cb[k]``
        must lower bound the cost contributed by rows ``k..n-1``. Rows are
        visited at least once by every warping path, so a per-row bound such
        as the LB_Keogh contributions of ``x`` is admissible.
    return_path:
        Also return the optimal path as a list of (i, j) pairs.
    """
    X, Y = as_series(x), as_series(y)
    n, m = len(X), len(Y)
    w = resolve_window(n, m, window)
    prev = [INF] * (m + 1)
    prev[0] = 0.0
    rows: List[List[float]] = []
    for i in range(n):
        lo = max(0, i - w)
        hi = min(m - 1, i + w)
        c = ((Y[lo:hi + 1] - X[i]) ** 2).sum(axis=1).tolist()
        cur = [INF] * (m + 1)
        left = INF
        rowmin = INF
        for k in range(hi - lo + 1):
            j = lo + k
            best = prev[j]
            up = prev[j + 1]
            if up < best:
                best = up
            if left < best:
                best = left
            v = c[k] + best
            cur[j + 1] = v
            left = v
            if v < rowmin:
                rowmin = v
        rest = cb[i + 1] if (cb is not None and i + 1 < n) else 0.0
        if rowmin + rest >= cutoff:
            return (INF, None) if return_path else INF
        if return_path:
            rows.append(cur)
        prev = cur
    total = prev[m]
    if not return_path:
        return total
    return total, _backtrack(rows, n, m)


def _backtrack(rows: List[List[float]], n: int, m: int) -> List[Tuple[int, int]]:
    i, j = n - 1, m - 1
    path = [(i, j)]
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            diag = rows[i - 1][j]
            up = rows[i - 1][j + 1]
            left = rows[i][j]
            if diag <= up and diag <= left:
                i, j = i - 1, j - 1
            elif up <= left:
                i -= 1
            else:
                j -= 1
        path.append((i, j))
    path.reverse()
    return path


def dtw_distance(x, y, window=None) -> float:
    """Square root of :func:`dtw`, a distance in the units of the data."""
    return math.sqrt(dtw(x, y, window))


def path_cost(x, y, path: Sequence[Tuple[int, int]]) -> float:
    """Cost of an arbitrary warping path (used to cross check ``dtw``)."""
    X, Y = as_series(x), as_series(y)
    return float(sum(((X[i] - Y[j]) ** 2).sum() for i, j in path))


def is_valid_path(path: Sequence[Tuple[int, int]], n: int, m: int, window=None) -> bool:
    """Boundary, monotonicity, continuity and band conditions."""
    if not path or tuple(path[0]) != (0, 0) or tuple(path[-1]) != (n - 1, m - 1):
        return False
    w = resolve_window(n, m, window)
    for (a, b), (c, d) in zip(path, path[1:]):
        if (c - a, d - b) not in ((1, 0), (0, 1), (1, 1)):
            return False
    return all(abs(i - j) <= w for i, j in path)


def znorm(x, eps: float = 1e-12) -> np.ndarray:
    """Z-normalise a 1-D series; constant series map to zeros."""
    a = np.asarray(x, dtype=float)
    s = a.std()
    if s < eps:
        return np.zeros_like(a)
    return (a - a.mean()) / s
