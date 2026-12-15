"""Synthetic data generators, so every demo and test is reproducible offline."""

from __future__ import annotations

import numpy as np


def cylinder_bell_funnel(n_per_class: int = 30, length: int = 128, seed: int = 0):
    """Saito's Cylinder-Bell-Funnel benchmark (1994).

    Each class is a plateau, a ramp up or a ramp down that starts at a random
    time a ~ U[16, 32] and lasts b - a ~ U[32, 96] samples, with amplitude
    6 + N(0, 1) and N(0, 1) noise everywhere. The random onset and duration are
    exactly the kind of variation that lock step (Euclidean) distance handles
    badly and DTW handles well.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    X, y = [], []
    for label in ("cylinder", "bell", "funnel"):
        for _ in range(n_per_class):
            a = rng.integers(16, 33)
            b = a + rng.integers(32, 97)
            b = min(b, length - 1)
            amp = 6.0 + rng.normal()
            chi = ((t >= a) & (t <= b)).astype(float)
            if label == "cylinder":
                shape = chi
            elif label == "bell":
                shape = chi * (t - a) / (b - a)
            else:
                shape = chi * (b - t) / (b - a)
            X.append(amp * shape + rng.normal(size=length))
            y.append(label)
    order = rng.permutation(len(X))
    return [X[i] for i in order], [y[i] for i in order]


def random_walk(length: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(size=length))


def plant_pattern(stream: np.ndarray, pattern: np.ndarray, at: int, scale: float = 3.0,
                  offset: float = 10.0, warp: float = 1.15, noise: float = 0.05,
                  seed: int = 0) -> np.ndarray:
    """Insert a time-stretched, rescaled, shifted copy of ``pattern``.

    The planted copy differs from the query in offset, amplitude and speed, so
    only z-normalised DTW will rank it first."""
    rng = np.random.default_rng(seed)
    n = len(pattern)
    m = int(round(n * warp))
    src = np.linspace(0, n - 1, m)
    stretched = np.interp(src, np.arange(n), pattern)
    out = np.array(stream, dtype=float)
    out[at:at + m] = offset + scale * stretched + noise * rng.normal(size=m)
    return out
