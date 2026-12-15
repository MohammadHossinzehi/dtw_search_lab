import numpy as np
import pytest

from dtwlab import KNNDTW, brute_force_search, subsequence_search, tune_window
from dtwlab.classify import brute_force_predict
from dtwlab.datasets import cylinder_bell_funnel, plant_pattern, random_walk
from dtwlab.search import rolling_mean_std


def test_rolling_stats_match_direct():
    data = random_walk(500, seed=1) + 1e6  # large offset stresses precision
    mean, std, centred = rolling_mean_std(data, 37)
    for s in (0, 100, 463):
        seg = centred[s:s + 37]
        assert mean[s] == pytest.approx(seg.mean(), abs=1e-9)
        assert std[s] == pytest.approx(seg.std(), rel=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_search_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    q = np.cumsum(rng.normal(size=int(rng.integers(8, 40))))
    data = random_walk(int(rng.integers(150, 400)), seed=seed + 50)
    for window in (0, 0.1, 0.3):
        fast = subsequence_search(data, q, window)
        ref = brute_force_search(data, q, window)
        assert fast.index == ref.index
        assert fast.distance == pytest.approx(ref.distance, rel=1e-9)


def test_search_finds_planted_pattern_and_prunes():
    rng = np.random.default_rng(0)
    q = np.cumsum(rng.normal(size=64))
    data = plant_pattern(random_walk(4000, seed=1), q, at=2500, warp=1.1)
    res = subsequence_search(data, q, window=0.1)
    assert abs(res.index - 2500) <= 8
    assert res.pruned_fraction > 0.9
    assert sum(v for k, v in res.stats.items() if k != "candidates") == res.stats["candidates"]


def test_search_handles_constant_regions():
    data = np.concatenate([np.zeros(50), random_walk(100, seed=3), np.ones(50)])
    q = random_walk(20, seed=4)
    assert subsequence_search(data, q, 0.1).index == brute_force_search(data, q, 0.1).index


@pytest.mark.parametrize("window", [0, 3, 0.1, None])
def test_pruned_1nn_matches_exhaustive(window):
    X, y = cylinder_bell_funnel(8, length=64, seed=2)
    Xtr, ytr, Xte = X[:12], y[:12], X[12:]
    clf = KNNDTW(window=window).fit(Xtr, ytr)
    assert clf.predict(Xte) == brute_force_predict(Xtr, ytr, Xte, window)


def test_dtw_beats_euclidean_on_cbf():
    X, y = cylinder_bell_funnel(20, seed=0)
    Xtr, ytr, Xte, yte = X[:30], y[:30], X[30:], y[30:]
    euclid = KNNDTW(window=0).fit(Xtr, ytr).score(Xte, yte)
    warped = KNNDTW(window=0.15).fit(Xtr, ytr).score(Xte, yte)
    assert warped >= euclid
    assert warped >= 0.9


def test_tune_window_prefers_narrow_on_ties():
    X, y = cylinder_bell_funnel(5, length=48, seed=4)
    out = tune_window(X, y, candidates=(0, 2, 4))
    best = out["best_window"]
    assert out["errors"][best] == min(out["errors"].values())
    assert all(w >= best for w, e in out["errors"].items() if e == out["errors"][best])
