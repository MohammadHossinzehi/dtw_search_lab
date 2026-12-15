"""dtwlab: dynamic time warping from first principles."""

from .bounds import envelope, lb_improved, lb_keogh, lb_kim
from .classify import KNNDTW, tune_window
from .core import cost_matrix, dtw, dtw_distance, is_valid_path, path_cost, znorm
from .dba import dba
from .search import brute_force_search, subsequence_search
from .softdtw import soft_dtw, soft_dtw_barycenter, soft_dtw_grad

__all__ = [
    "dtw", "dtw_distance", "cost_matrix", "path_cost", "is_valid_path", "znorm",
    "envelope", "lb_kim", "lb_keogh", "lb_improved",
    "subsequence_search", "brute_force_search",
    "dba", "soft_dtw", "soft_dtw_grad", "soft_dtw_barycenter",
    "KNNDTW", "tune_window",
]
__version__ = "1.0.0"
