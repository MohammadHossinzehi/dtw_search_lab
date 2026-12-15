# dtw_search_lab

Dynamic time warping from first principles in NumPy: exact banded DTW with early abandoning, O(n) streaming envelopes, the LB_Kim / LB_Keogh / LB_Improved lower bound family, a UCR suite style subsequence search, a pruned 1NN classifier with window tuning, DTW Barycenter Averaging, and soft DTW with analytic gradients and barycenters.

Every fast path in here is *exact*. The test suite checks each one against a slow oracle that cannot be wrong in the same way: DTW against exhaustive enumeration of every warping path, streaming envelopes against a naive scan, pruned search and pruned 1NN against brute force, soft DTW gradients against finite differences.

## Why this exists

Euclidean distance compares two time series point by point, so a heartbeat that arrives 40 ms late, or a gesture performed a little slower, looks completely different. DTW fixes this by finding the cheapest monotone alignment between the two series, but the textbook algorithm is O(n²) per pair and a naive similarity search is hopeless on long streams.

The interesting engineering is in making DTW cheap without making it approximate: bounds that are guaranteed to be no larger than the true distance, ordered so the cheap ones run first, and a DP that stops the moment it provably cannot win. That is what this repository implements and verifies.

## Quick start

Requires Python 3.9+ and NumPy. Tests use pytest.

```bash
pip install numpy pytest
python -m pytest -q                         # 324 tests, a few seconds

python -m dtwlab align --n 16                # draw an optimal warping path
python -m dtwlab classify                    # 1NN on Cylinder Bell Funnel
python -m dtwlab search --verify             # UCR style search, checked against brute force
python -m dtwlab average                     # DBA vs the arithmetic mean
```

As a library:

```python
import numpy as np
from dtwlab import dtw, lb_keogh, subsequence_search, KNNDTW, dba, soft_dtw_grad

x = np.sin(np.linspace(0, 6, 100))
y = np.sin(np.linspace(0, 6, 100) ** 1.1)

cost, path = dtw(x, y, window=10, return_path=True)   # accumulated squared cost
assert lb_keogh(x, y, 10) <= cost                      # always true

hit = subsequence_search(long_stream, query, window=0.05)
print(hit.index, hit.stats)                            # where, and how much was pruned

clf = KNNDTW(window=0.1).fit(X_train, y_train)
avg = dba(list_of_series).average
value, grad = soft_dtw_grad(x, y, gamma=0.5)
```

## What is inside

| Module | Contents |
| --- | --- |
| `core.py` | Banded DTW (Sakoe Chiba, absolute or fractional width) for univariate and multivariate series, path backtracking, early abandoning with a suffix lower bound, path validity checker |
| `bounds.py` | Lemire's two deque streaming envelope (O(n) for any band width), LB_KimFL, LB_Keogh, LB_Improved, per index contributions and suffix sums |
| `search.py` | Subsequence search under z normalised DTW with prefix sum rolling statistics and the full cascade: LB_Kim, LB_Keogh EQ, LB_Keogh EC, early abandoning DTW |
| `classify.py` | 1NN DTW visiting candidates in lower bound order, leave one out window tuning |
| `dba.py` | DTW Barycenter Averaging with medoid initialisation |
| `softdtw.py` | Soft DTW value, expected alignment matrix via the backward recursion, gradient with respect to the input, barycenter by gradient descent with Armijo backtracking |
| `datasets.py` | Cylinder Bell Funnel generator, random walks, planting warped and rescaled patterns into a stream |

## Results from the demos

Subsequence search, query length 128, band 5%, pattern planted with a 15% time stretch, an amplitude change and an offset:

| Stream length | Candidates | Pruned by LB_Kim | by LB_Keogh EQ | by LB_Keogh EC | DTW abandoned early | DTW completed | Time | Brute force |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,000 | 7,873 | 4,689 | 2,607 | 145 | 233 | 199 (2.5%) | 0.18 s | 3.65 s |
| 20,000 | 19,873 | 12,680 | 6,467 | 258 | 269 | 199 (1.0%) | 0.21 s | |

Brute force finds the same match, and the speedup grows with the stream because the best so far tightens early and almost everything after that is pruned in O(1) or O(n).

1NN on Cylinder Bell Funnel (60 training and 60 test series, length 128):

| Distance | Accuracy | DTW calls needed out of 3,600 |
| --- | ---: | ---: |
| Euclidean (band 0) | 0.900 | 60 |
| DTW, band 4 (chosen by leave one out) | 0.933 | 592 |
| DTW, unconstrained | 0.983 | 3,536 |

Two honest observations. CBF has onsets that vary by up to 16 samples and durations by up to 64, so a narrow band is too tight here; leave one out on 60 series picked band 4 because everything from 4 upwards tied at zero error, and the tie break prefers the narrowest band. And the unconstrained band barely prunes at all, because LB_Keogh with a huge envelope is almost vacuous. That trade off between band width, accuracy and pruning power is the whole story of practical DTW.

DBA vs arithmetic mean (total DTW cost from the average to the 10 series in each class):

| Class | Medoid start | DBA result | Arithmetic mean |
| --- | ---: | ---: | ---: |
| cylinder | 1354.1 | 929.4 | 1812.4 |
| bell | 2518.0 | 1272.1 | 2713.2 |
| funnel | 950.2 | 639.9 | 1399.8 |

## Design notes

**Squared costs, no square root.** `dtw` returns the accumulated squared Euclidean cost, like the UCR suite. Lower bounds compose additively in that space, and comparing squared values avoids a `sqrt` in the inner loop. `dtw_distance` takes the root for reporting.

**Unequal lengths.** The band is `|i − j| <= w`, widened to `|n − m|` when the lengths differ so that a path always exists. A slanted band looks nicer but can lose connectivity when the lengths differ a lot and the band is narrow; the test suite would catch that, so I kept the version that is always correct.

**The suffix bound uses `cb[i + 1]`, not `cb[i + r + 1]`.** The UCR code abandons row `i` using the bound from index `i + r + 1` because its bound is indexed by the *other* series. Here the bound is always indexed by the rows of the DP (`search.py` picks the argument order to make that true), and since every warping path visits every remaining row at least once, `cb[i + 1]` is admissible and tighter. The exactness tests are what make me comfortable with that change.

**Normalising the stream envelope.** LB_Keogh EC needs the envelope of each normalised candidate. Recomputing it per candidate is O(n) work that throws away most of the pruning benefit, so the envelope of the whole stream is computed once. Z normalisation is an increasing affine map, so normalising a min or max gives the min or max of the normalised values; near the candidate's edges the window also covers points outside the candidate, which only widens the envelope. The bound gets slightly looser and stays valid.

**Rolling statistics.** Means and standard deviations of all windows come from prefix sums of the *centred* stream. Without centring, `E[x²] − E[x]²` loses most of its digits on data with a large offset; there is a test with a 10⁶ offset for exactly this.

**LB_Improved.** Lemire's second pass projects `x` onto `y`'s envelope and adds the distance from `y` to the envelope of that projection. Property tests check `LB_Keogh <= LB_Improved <= DTW` on 200 random pairs at five band widths, including integer valued series with many ties.

**Soft DTW.** The forward pass uses a numerically stable soft minimum (subtract the hard minimum before exponentiating), and the backward pass is the expected alignment recursion from Cuturi and Blondel. Tests check the gradient against central differences, that soft DTW never exceeds DTW, that it increases towards DTW as gamma shrinks, and that the expected alignment has probability one at both corners.

## Testing

```
tests/test_core.py              exhaustive path enumeration oracle (checked against Delannoy numbers), early abandoning
tests/test_bounds.py            envelope vs naive, every bound <= DTW, cumulative bound exactness
tests/test_search_classify.py   pruned search and 1NN vs brute force, rolling statistics precision
tests/test_averaging.py         DBA monotonicity, soft DTW gradients and limits, barycenter descent
```

## References

* H. Sakoe and S. Chiba, *Dynamic programming algorithm optimization for spoken word recognition*, 1978.
* E. Keogh and C. A. Ratanamahatana, *Exact indexing of dynamic time warping*, 2005.
* D. Lemire, *Streaming maximum minimum filter using no more than three comparisons per element*, 2006, and *Faster retrieval with a two pass dynamic time warping lower bound*, 2009.
* T. Rakthanmanon et al., *Searching and mining trillions of time series subsequences under dynamic time warping*, KDD 2012.
* F. Petitjean, A. Ketterlin and P. Gançarski, *A global averaging method for dynamic time warping*, 2011.
* M. Cuturi and M. Blondel, *Soft DTW: a differentiable loss function for time series*, ICML 2017.
* N. Saito, *Local feature extraction and its applications using a library of bases*, 1994 (Cylinder Bell Funnel).

## License

MIT
