from __future__ import annotations

import numpy as np
import pandas as pd


def portfolio_series(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    clean = returns.dropna(axis=0, how="any")
    return pd.Series(clean @ weights, index=clean.index)


def sharpe_ratio(returns: pd.DataFrame, weights: np.ndarray, annualization: float | None = None) -> float:
    series = portfolio_series(returns=returns, weights=weights)
    volatility = series.std(ddof=0)
    if volatility == 0 or np.isnan(volatility):
        return np.nan
    sr = float(series.mean() / volatility)
    if annualization is not None:
        sr *= annualization**0.5
    return sr
