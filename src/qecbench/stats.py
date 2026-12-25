"""Interval estimates and hypothesis tests used throughout the benchmark."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

Z95 = 1.959963984540054


def mean_sd_ci(x, conf: float = 0.95):
    """Mean, sample SD (ddof=1) and Student-t interval on the mean of batch values."""
    x = np.asarray(x, dtype=float)
    n = x.size
    m = x.mean()
    s = x.std(ddof=1)
    t = sps.t.ppf(0.5 + conf / 2.0, n - 1)
    half = t * s / np.sqrt(n)
    return m, s, m - half, m + half


def wilson(k: int, n: int, conf: float = 0.95):
    """Wilson score interval for a binomial proportion. Good for small p."""
    z = sps.norm.ppf(0.5 + conf / 2.0)
    phat = k / n
    denom = 1.0 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def clopper_pearson(k: int, n: int, conf: float = 0.95):
    """Exact (conservative) binomial interval."""
    a = 1.0 - conf
    lo = 0.0 if k == 0 else sps.beta.ppf(a / 2.0, k, n - k + 1)
    hi = 1.0 if k == n else sps.beta.ppf(1.0 - a / 2.0, k + 1, n - k)
    return lo, hi


def welch_p(x, y) -> tuple[float, float]:
    """Welch's two-sided t-test on two independent samples (unequal variances)."""
    res = sps.ttest_ind(x, y, equal_var=False)
    return float(res.statistic), float(res.pvalue)


def gain_sd(u, su, c, sc):
    """Ratio R = u/c with first-order propagated uncertainty."""
    r = u / c
    return r, r * np.sqrt((su / u) ** 2 + (sc / c) ** 2)
