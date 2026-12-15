"""Command line demos: ``python -m dtwlab {align,classify,search,average}``."""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from . import KNNDTW, dba, dtw, subsequence_search, brute_force_search, tune_window
from .datasets import cylinder_bell_funnel, plant_pattern, random_walk


def cmd_align(args):
    x = np.sin(np.linspace(0, 2 * np.pi, args.n))
    y = np.sin(np.linspace(0, 2 * np.pi, args.n) ** 1.3 / (2 * np.pi) ** 0.3)
    cost, path = dtw(x, y, args.window, return_path=True)
    grid = [["." for _ in range(args.n)] for _ in range(args.n)]
    for i, j in path:
        grid[i][j] = "#"
    print("warping path (rows = x, columns = y):")
    for row in grid:
        print(" ".join(row))
    print(f"\nDTW cost {cost:.4f}   lock step cost {float(((x - y) ** 2).sum()):.4f}")


def cmd_classify(args):
    X, y = cylinder_bell_funnel(args.per_class * 2, seed=args.seed)
    half = len(X) // 2
    Xtr, ytr, Xte, yte = X[:half], y[:half], X[half:], y[half:]
    tuned = tune_window(Xtr, ytr)
    print("leave one out error by window:",
          {w: round(e, 3) for w, e in tuned["errors"].items()})
    for name, w in (("euclidean (w=0)", 0), ("full DTW", None),
                    (f"tuned DTW (w={tuned['best_window']})", tuned["best_window"])):
        clf = KNNDTW(window=w).fit(Xtr, ytr)
        t = time.perf_counter()
        acc = clf.score(Xte, yte)
        dt = time.perf_counter() - t
        total = len(Xte) * len(Xtr)
        print(f"{name:24s} accuracy {acc:.3f}  DTW calls {clf.stats['dtw_calls']}/{total}"
              f"  ({dt:.2f}s)")


def cmd_search(args):
    rng = np.random.default_rng(args.seed)
    query = np.cumsum(rng.normal(size=args.qlen))
    data = random_walk(args.length, seed=args.seed + 1)
    at = args.length // 3
    data = plant_pattern(data, query, at, seed=args.seed)
    t = time.perf_counter()
    res = subsequence_search(data, query, window=args.window)
    fast = time.perf_counter() - t
    print(f"best match at {res.index} (pattern planted at {at}), "
          f"distance {math.sqrt(res.distance):.4f}")
    for k, v in res.stats.items():
        print(f"  {k:16s} {v}")
    print(f"  full DTW computed for {100 * (1 - res.pruned_fraction):.2f}% of candidates, {fast:.2f}s")
    if args.verify:
        t = time.perf_counter()
        ref = brute_force_search(data, query, window=args.window)
        print(f"brute force agrees: {ref.index == res.index} ({time.perf_counter() - t:.2f}s)")


def cmd_average(args):
    X, y = cylinder_bell_funnel(args.per_class, seed=args.seed)
    for label in ("cylinder", "bell", "funnel"):
        group = [x for x, l in zip(X, y) if l == label]
        res = dba(group, n_iter=args.iters, window=0.1)
        naive = np.mean(group, axis=0)
        naive_cost = sum(dtw(naive, s, 0.1) for s in group)
        print(f"{label:9s} DBA inertia {res.inertia[0]:9.1f} -> {res.inertia[-1]:9.1f} "
              f"in {res.iterations} iters; arithmetic mean gives {naive_cost:9.1f}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="dtwlab", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("align", help="print an optimal warping path")
    a.add_argument("--n", type=int, default=24)
    a.add_argument("--window", type=int, default=None)
    a.set_defaults(func=cmd_align)
    c = sub.add_parser("classify", help="1-NN on Cylinder-Bell-Funnel")
    c.add_argument("--per-class", type=int, default=20)
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(func=cmd_classify)
    s = sub.add_parser("search", help="UCR style subsequence search")
    s.add_argument("--length", type=int, default=20000)
    s.add_argument("--qlen", type=int, default=128)
    s.add_argument("--window", type=float, default=0.05)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--verify", action="store_true")
    s.set_defaults(func=cmd_search)
    v = sub.add_parser("average", help="DBA vs arithmetic mean")
    v.add_argument("--per-class", type=int, default=10)
    v.add_argument("--iters", type=int, default=15)
    v.add_argument("--seed", type=int, default=0)
    v.set_defaults(func=cmd_average)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
