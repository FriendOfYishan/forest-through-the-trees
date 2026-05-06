from __future__ import annotations

import numpy as np


def cross_sectional_r2(alphas: np.ndarray, mean_returns: np.ndarray) -> float:
    numerator = float(np.sum(np.square(alphas)))
    denominator = float(np.sum(np.square(mean_returns)))
    if denominator == 0:
        return np.nan
    return 1.0 - numerator / denominator
