"""Soft-DTW and its gradient (Cuturi and Blondel, ICML 2017).

Soft-DTW replaces the hard minimum in the DTW recursion with

    softmin_g(a, b, c) = -g * log(exp(-a/g) + exp(-b/g) + exp(-c/g))

which makes the value differentiable in the inputs. As g -> 0 it converges to
DTW from below (softmin <= min, so soft-DTW <= DTW for every g > 0).

The gradient with respect to the local cost matrix is the "expected
alignment" E: E[i, j] is the probability, under the Gibbs distribution over
warping paths, that the path passes through (i, j). It is computed by the
backward recursion of the paper in O(nm), and the chain rule through the
squared Euclidean cost gives  dL/dx_i = sum_j 2 E[i, j] (x_i - y_j).
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

from .core import as_series, cost_matrix


def _softmin(a: float, b: float, c: float, gamma: float) -> float:
    m = min(a, b, c)
    if m == math.inf:
        return math.inf
    s = math.exp((m - a) / gamma) + math.exp((m - b) / gamma) + math.exp((m - c) / gamma)
    return m - gamma * math.log(s)


def _forward(D: np.ndarray, gamma: float) -> np.ndarray:
    n, m = D.shape
    R = np.full((n + 2, m + 2), math.inf)
    R[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            R[i, j] = D[i - 1, j - 1] + _softmin(R[i - 1, j - 1], R[i - 1, j], R[i, j - 1], gamma)
    return R


def soft_dtw(x, y, gamma: float = 1.0) -> float:
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    D = cost_matrix(x, y)
    n, m = D.shape
    return float(_forward(D, gamma)[n, m])


def soft_dtw_alignment(x, y, gamma: float = 1.0) -> Tuple[float, np.ndarray]:
    """Value and expected alignment matrix E (the gradient w.r.t. D)."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    D = cost_matrix(x, y)
    n, m = D.shape
    R = _forward(D, gamma)
    value = float(R[n, m])
    Dp = np.zeros((n + 2, m + 2))
    Dp[1:n + 1, 1:m + 1] = D
    R[1:n + 1, m + 1] = -math.inf
    R[n + 1, 1:m + 1] = -math.inf
    R[n + 1, m + 1] = R[n, m]
    E = np.zeros((n + 2, m + 2))
    E[n + 1, m + 1] = 1.0
    for j in range(m, 0, -1):
        for i in range(n, 0, -1):
            r = R[i, j]
            a = math.exp((R[i + 1, j] - r - Dp[i + 1, j]) / gamma)
            b = math.exp((R[i, j + 1] - r - Dp[i, j + 1]) / gamma)
            c = math.exp((R[i + 1, j + 1] - r - Dp[i + 1, j + 1]) / gamma)
            E[i, j] = E[i + 1, j] * a + E[i, j + 1] * b + E[i + 1, j + 1] * c
    return value, E[1:n + 1, 1:m + 1]


def soft_dtw_grad(x, y, gamma: float = 1.0) -> Tuple[float, np.ndarray]:
    """Value and gradient with respect to ``x`` (same shape as ``x``)."""
    X, Y = as_series(x), as_series(y)
    value, E = soft_dtw_alignment(X, Y, gamma)
    G = 2.0 * (E.sum(axis=1)[:, None] * X - E @ Y)
    if np.asarray(x).ndim == 1:
        G = G[:, 0]
    return value, G


def soft_dtw_barycenter(series: Sequence, gamma: float = 1.0, n_iter: int = 100,
                        init=None, weights=None):
    """Minimise sum_k w_k soft_dtw(z, s_k) by gradient descent with Armijo
    backtracking. Returns (barycenter, objective history); the history is
    non-increasing by construction of the line search."""
    data = [as_series(s) for s in series]
    w = np.ones(len(data)) / len(data) if weights is None else np.asarray(weights, float)
    z = as_series(init).copy() if init is not None else np.mean([d for d in data if len(d) == len(data[0])], axis=0)

    def objective(zz):
        total, grad = 0.0, np.zeros_like(zz)
        for wk, s in zip(w, data):
            v, g = soft_dtw_grad(zz, s, gamma)
            total += wk * v
            grad += wk * g
        return total, grad

    f, g = objective(z)
    history = [f]
    step = 1.0
    for _ in range(n_iter):
        gg = float((g * g).sum())
        if gg < 1e-18:
            break
        while True:
            cand = z - step * g
            fc, gc = objective(cand)
            if fc <= f - 1e-4 * step * gg or step < 1e-12:
                break
            step *= 0.5
        if fc > f:
            break
        z, f, g = cand, fc, gc
        history.append(f)
        step *= 2.0
    out = z[:, 0] if z.shape[1] == 1 else z
    return out, history
