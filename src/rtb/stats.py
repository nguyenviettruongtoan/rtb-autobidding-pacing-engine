"""Student-t 95% confidence intervals across independent seeds."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.stats import t as student_t


def mean_ci95(values: np.ndarray | list[float]) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mu = float(np.mean(arr))
    if n == 1:
        return mu, 0.0, 0.0
    sd = float(np.std(arr, ddof=1))
    hw = float(student_t.ppf(0.975, df=n - 1)) * sd / math.sqrt(n)
    return mu, hw, sd
