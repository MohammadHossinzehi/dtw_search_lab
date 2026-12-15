import itertools
import math

import numpy as np
import pytest

from dtwlab import cost_matrix, dtw, dtw_distance, is_valid_path, path_cost
from dtwlab.core import resolve_window


def all_paths(n, m, w):
    """Every warping path inside the band, by exhaustive recursion."""
    out = []

    def rec(i, j, acc):
        if abs(i - j) > w:
            return
        acc.append((i, j))
        if (i, j) == (n - 1, m - 1):
            out.append(list(acc))
        else:
            for di, dj in ((1, 1), (1, 0), (0, 1)):
                if i + di < n and j + dj < m:
                    rec(i + di, j + dj, acc)
        acc.pop()

    rec(0, 0, [])
    return out


def delannoy(n, m):
    return sum(math.comb(m, k) * math.comb(n, k) * 2 ** k for k in range(min(n, m) + 1))


def test_path_enumeration_matches_delannoy_numbers():
    for n in range(1, 6):
        for m in range(1, 6):
            assert len(all_paths(n, m, 99)) == delannoy(n - 1, m - 1)


@pytest.mark.parametrize("seed", range(40))
def test_dtw_equals_exhaustive_minimum(seed):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(1, 7, size=2)
    dim = 1 if seed % 3 else 2
    x = rng.normal(size=(n, dim)).squeeze(-1) if dim == 1 else rng.normal(size=(n, dim))
    y = rng.normal(size=(m, dim)).squeeze(-1) if dim == 1 else rng.normal(size=(m, dim))
    for window in (None, 0, 1, 2):
        w = resolve_window(n, m, window)
        best = min(path_cost(x, y, p) for p in all_paths(n, m, w))
        got, path = dtw(x, y, window, return_path=True)
        assert got == pytest.approx(best, rel=1e-12, abs=1e-12)
        assert is_valid_path(path, n, m, window)
        assert path_cost(x, y, path) == pytest.approx(got, rel=1e-12, abs=1e-12)


def test_zero_window_is_squared_euclidean():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=50), rng.normal(size=50)
    assert dtw(x, y, 0) == pytest.approx(float(((x - y) ** 2).sum()))


def test_symmetry_identity_and_monotone_in_window():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=40), rng.normal(size=35)
    assert dtw(x, x) == 0.0
    assert dtw(x, y, 7) == pytest.approx(dtw(y, x, 7))
    costs = [dtw(x, y, w) for w in (5, 6, 8, 12, 20, None)]
    assert all(a >= b - 1e-12 for a, b in zip(costs, costs[1:]))


def test_warped_copy_has_much_smaller_dtw_than_euclidean():
    t = np.linspace(0, 1, 100)
    x = np.sin(2 * np.pi * t)
    y = np.sin(2 * np.pi * t ** 1.5)
    assert dtw(x, y) < 0.1 * float(((x - y) ** 2).sum())


@pytest.mark.parametrize("seed", range(15))
def test_early_abandoning_is_exact(seed):
    rng = np.random.default_rng(100 + seed)
    x, y = rng.normal(size=30), rng.normal(size=30)
    true = dtw(x, y, 4)
    assert dtw(x, y, 4, cutoff=true * 1.0001 + 1e-9) == pytest.approx(true)
    assert dtw(x, y, 4, cutoff=true * 0.5) == math.inf


def test_fractional_window_and_validation():
    assert resolve_window(100, 100, 0.1) == 10
    assert resolve_window(100, 90, 0) == 10  # widened so a path exists
    with pytest.raises(ValueError):
        dtw([1.0, np.nan], [1.0])
    with pytest.raises(ValueError):
        dtw([], [1.0])


def test_cost_matrix_and_distance():
    x, y = [0.0, 1.0], [0.0, 2.0, 3.0]
    assert cost_matrix(x, y).tolist() == [[0, 4, 9], [1, 1, 4]]
    assert dtw_distance([0, 0], [3, 3]) == pytest.approx(math.sqrt(18))
