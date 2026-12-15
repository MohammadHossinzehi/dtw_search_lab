import numpy as np
import pytest

from dtwlab import dtw, envelope, lb_improved, lb_keogh, lb_kim
from dtwlab.bounds import envelope_naive, keogh_contributions, suffix_bound


@pytest.mark.parametrize("seed", range(30))
def test_streaming_envelope_matches_naive(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 60))
    # rounded values create plateaus and ties, the hard case for the deques
    y = np.round(rng.normal(size=n), 1)
    for w in (0, 1, 3, 10, 100):
        L, U = envelope(y, w)
        L2, U2 = envelope_naive(y, w)
        assert np.array_equal(L, L2) and np.array_equal(U, U2)


def series(rng, n, kind):
    if kind == 0:
        return rng.normal(size=n)
    if kind == 1:
        return np.cumsum(rng.normal(size=n))
    return np.round(rng.normal(size=n))  # many ties


@pytest.mark.parametrize("seed", range(200))
def test_bounds_never_exceed_dtw(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 40))
    x, y = series(rng, n, seed % 3), series(rng, n, (seed // 3) % 3)
    for w in (0, 1, 2, 5, n):
        d = dtw(x, y, w)
        kim = lb_kim(x, y)
        keogh = lb_keogh(x, y, w)
        improved = lb_improved(x, y, w)
        tol = 1e-9 * (1 + d)
        assert kim <= d + tol
        assert keogh <= d + tol
        assert lb_keogh(y, x, w) <= d + tol
        assert keogh - tol <= improved <= d + tol


def test_lb_kim_unequal_lengths():
    rng = np.random.default_rng(5)
    for _ in range(50):
        x, y = rng.normal(size=rng.integers(1, 20)), rng.normal(size=rng.integers(1, 20))
        assert lb_kim(x, y) <= dtw(x, y) + 1e-12


def test_window_zero_keogh_is_exact():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=25), rng.normal(size=25)
    assert lb_keogh(x, y, 0) == pytest.approx(dtw(x, y, 0))


def test_suffix_bound_and_contributions():
    L, U = np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0])
    c = keogh_contributions(np.array([2.0, 0.5, -1.0]), L, U)
    assert c.tolist() == [1.0, 0.0, 1.0]
    assert suffix_bound(c).tolist() == [2.0, 1.0, 1.0]


def test_cumulative_bound_abandoning_stays_exact():
    rng = np.random.default_rng(9)
    for _ in range(100):
        x, y = rng.normal(size=32), rng.normal(size=32)
        w = 3
        L, U = envelope(y, w)
        cb = suffix_bound(keogh_contributions(x, L, U))
        true = dtw(x, y, w)
        assert dtw(x, y, w, cutoff=true + 1e-9, cb=cb) == pytest.approx(true)
