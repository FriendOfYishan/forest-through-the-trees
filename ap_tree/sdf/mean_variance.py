from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_moments(returns: pd.DataFrame, covariance_jitter: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    clean = returns.dropna(axis=0, how="any")
    if clean.empty:
        raise ValueError("No complete observations available to estimate moments.")

    mu = clean.mean(axis=0).to_numpy()
    sigma = np.cov(clean.to_numpy(), rowvar=False)
    if sigma.ndim == 0:
        sigma = np.array([[float(sigma)]])
    sigma = sigma + covariance_jitter * np.eye(sigma.shape[0])
    return mu, sigma
