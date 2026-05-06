from __future__ import annotations

import numpy as np
import pandas as pd


def nonzero_weight_mask(weights: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    return np.abs(weights) > tolerance


def prune_return_matrix(
    returns: pd.DataFrame,
    weights: np.ndarray,
    tolerance: float = 1e-6,
) -> tuple[pd.DataFrame, np.ndarray]:
    mask = nonzero_weight_mask(weights=weights, tolerance=tolerance)
    return returns.loc[:, mask], weights[mask]
