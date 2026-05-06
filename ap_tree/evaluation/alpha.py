from __future__ import annotations

import numpy as np
import pandas as pd


def compute_alpha(portfolio_returns: pd.Series, factors: pd.DataFrame) -> float:
    aligned = pd.concat(
        [portfolio_returns.rename("portfolio"), factors],
        axis=1,
        join="inner",
    ).dropna()
    y = aligned["portfolio"].to_numpy()
    x = aligned.drop(columns="portfolio").to_numpy()
    x = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return float(beta[0])
