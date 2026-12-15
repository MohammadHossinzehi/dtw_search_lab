import numpy as np
import pytest

from dtwlab import dba, dtw, soft_dtw, soft_dtw_barycenter, soft_dtw_grad
from dtwlab.datasets import cylinder_bell_funnel
from dtwlab.softdtw import soft_dtw_alignment


def test_dba_inertia_is_non_increasing_and_beats_mean():
    X, y = cylinder_bell_funnel(10, length=64, seed=1)
    group = [x for x, l in zip(X, y) if l == "bell"]
    res = dba(group, n_iter=20)
    assert all(b <= a + 1e-9 for a, b in zip(res.inertia, res.inertia[1:]))
    mean_cost = sum(dtw(np.mean(group, axis=0), s) for s in group)
    assert res.inertia[-1] < mean_cost


def test_dba_of_identical_series_is_that_series():
    s = np.sin(np.linspace(0, 6, 30))
    res = dba([s, s, s], n_iter=5)
    assert np.allclose(res.average, s)
    assert res.inertia[-1] == pytest.approx(0.0)


def test_dba_multivariate_and_unequal_lengths():
    rng = np.random.default_rng(0)
    group = [rng.normal(size=(n, 2)) for n in (20, 25, 30)]
    res = dba(group, n_iter=10)
    assert res.average.shape[1] == 2
    assert all(b <= a + 1e-9 for a, b in zip(res.inertia, res.inertia[1:]))


@pytest.mark.parametrize("seed", range(6))
def test_soft_dtw_gradient_matches_finite_differences(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(7, 2)) if seed % 2 else rng.normal(size=8)
    y = rng.normal(size=(9, 2)) if seed % 2 else rng.normal(size=6)
    gamma = [0.1, 0.5, 1.0, 2.0, 0.3, 5.0][seed]
    _, g = soft_dtw_grad(x, y, gamma)
    h = 1e-6
    num = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp, xm = x.copy(), x.copy()
        xp[idx] += h
        xm[idx] -= h
        num[idx] = (soft_dtw(xp, y, gamma) - soft_dtw(xm, y, gamma)) / (2 * h)
    assert np.allclose(g, num, rtol=1e-5, atol=1e-6)


def test_soft_dtw_bounds_and_limit():
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=12), rng.normal(size=15)
    hard = dtw(x, y)
    vals = [soft_dtw(x, y, g) for g in (1.0, 0.1, 0.01, 0.001)]
    assert all(v <= hard + 1e-12 for v in vals)
    assert all(a <= b + 1e-12 for a, b in zip(vals, vals[1:]))
    assert vals[-1] == pytest.approx(hard, abs=0.05)


def test_expected_alignment_is_a_path_distribution():
    rng = np.random.default_rng(8)
    _, E = soft_dtw_alignment(rng.normal(size=6), rng.normal(size=6), 1.0)
    assert E[0, 0] == pytest.approx(1.0) and E[-1, -1] == pytest.approx(1.0)
    assert np.all(E >= -1e-12) and np.all(E <= 1 + 1e-12)
    # every path crosses each anti-diagonal band i + j in {k, k + 1} at least once
    assert E.sum() >= 6 - 1e-9


def test_soft_barycenter_decreases_objective():
    X, y = cylinder_bell_funnel(5, length=40, seed=3)
    group = [x for x, l in zip(X, y) if l == "funnel"]
    z, hist = soft_dtw_barycenter(group, gamma=1.0, n_iter=15)
    assert len(z) == 40
    assert all(b <= a + 1e-9 for a, b in zip(hist, hist[1:]))
    assert hist[-1] < hist[0]
