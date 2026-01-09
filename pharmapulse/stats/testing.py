from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional, List
import numpy as np
from scipy import stats

@dataclass(frozen=True)
class TestResult:
    metric: str
    group_a: str
    group_b: str
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    effect_cohens_d: float
    p_value: float
    test: str

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(float)
    b = b.astype(float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s1 = np.var(a, ddof=1)
    s2 = np.var(b, ddof=1)
    s = np.sqrt(((len(a)-1)*s1 + (len(b)-1)*s2) / (len(a)+len(b)-2))
    if s == 0:
        return 0.0
    return (np.mean(a) - np.mean(b)) / s

def two_sample_test(a: np.ndarray, b: np.ndarray, metric="rating") -> TestResult:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    # Use Mann–Whitney if non-normal-ish or small; otherwise t-test
    test_name = "mannwhitneyu"
    try:
        stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    except Exception:
        test_name = "ttest_ind"
        stat, p = stats.ttest_ind(a, b, equal_var=False)

    return TestResult(
        metric=metric,
        group_a="A",
        group_b="B",
        n_a=len(a),
        n_b=len(b),
        mean_a=float(np.mean(a)) if len(a) else float("nan"),
        mean_b=float(np.mean(b)) if len(b) else float("nan"),
        effect_cohens_d=float(cohens_d(a, b)),
        p_value=float(p),
        test=test_name
    )

def benjamini_hochberg(p_values: List[float], alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (rejected, q_values)."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(1, n+1))
    q = np.minimum.accumulate(q[::-1])[::-1]  # monotone
    rejected = q <= alpha
    # unpermute
    q_un = np.empty_like(q)
    rej_un = np.empty_like(rejected)
    q_un[order] = q
    rej_un[order] = rejected
    return rej_un, q_un
