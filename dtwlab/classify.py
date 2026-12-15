"""One nearest neighbour classification under DTW, with exact pruning.

1-NN DTW is the classic strong baseline for time series classification. The
expensive part is the distance computations, so candidates are visited in
increasing LB_Keogh order and the scan stops as soon as the next lower bound
cannot beat the best distance found so far. The remaining DTW calls use early
abandoning. Predictions are identical to an exhaustive scan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .bounds import envelope, keogh_contributions, lb_kim, suffix_bound
from .core import INF, dtw, resolve_window


@dataclass
class KNNDTW:
    window: object = 0.1
    stats: Dict[str, int] = field(default_factory=dict)

    def fit(self, X, y) -> "KNNDTW":
        self.X_ = [np.asarray(s, dtype=float) for s in X]
        self.y_ = list(y)
        lengths = {len(s) for s in self.X_}
        if len(lengths) != 1:
            raise ValueError("KNNDTW uses LB_Keogh and needs equal length series")
        n = lengths.pop()
        self.w_ = resolve_window(n, n, self.window)
        self.env_ = [envelope(s, self.w_) for s in self.X_]
        self.stats = {"queries": 0, "dtw_calls": 0, "pruned": 0}
        return self

    def nearest(self, q, exclude: Optional[int] = None):
        q = np.asarray(q, dtype=float)
        lbs = []
        for k, (L, U) in enumerate(self.env_):
            if k == exclude:
                continue
            contrib = keogh_contributions(q, L, U)
            lb = max(contrib.sum(), lb_kim(q, self.X_[k]))
            lbs.append((lb, k, contrib))
        lbs.sort(key=lambda t: (t[0], t[1]))
        best, best_k = INF, -1
        for pos, (lb, k, contrib) in enumerate(lbs):
            if lb >= best:
                self.stats["pruned"] += len(lbs) - pos
                break
            self.stats["dtw_calls"] += 1
            d = dtw(q, self.X_[k], self.w_, cutoff=best, cb=suffix_bound(contrib))
            if d < best or (d == best and k < best_k):
                best, best_k = d, k
        self.stats["queries"] += 1
        return best_k, best

    def predict(self, Q) -> List:
        return [self.y_[self.nearest(q)[0]] for q in Q]

    def score(self, Q, labels) -> float:
        pred = self.predict(Q)
        return float(np.mean([p == t for p, t in zip(pred, labels)]))

    def loocv_error(self) -> float:
        wrong = 0
        for k, s in enumerate(self.X_):
            j, _ = self.nearest(s, exclude=k)
            wrong += self.y_[j] != self.y_[k]
        return wrong / len(self.X_)


def brute_force_predict(X, y, Q, window=0.1) -> List:
    out = []
    for q in Q:
        d = [dtw(q, s, window) for s in X]
        out.append(y[int(np.argmin(d))])
    return out


def tune_window(X, y, candidates: Sequence = (0, 1, 2, 4, 6, 8, 12, 16, 24)) -> Dict:
    """Pick the band width with the lowest leave-one-out 1-NN error.

    Ties go to the narrowest window: it is cheaper and, empirically, narrow
    bands generalise better (Ratanamahatana and Keogh, 2004)."""
    errors = {}
    for w in candidates:
        errors[w] = KNNDTW(window=w).fit(X, y).loocv_error()
    best = min(errors, key=lambda w: (errors[w], w))
    return {"best_window": best, "errors": errors}
