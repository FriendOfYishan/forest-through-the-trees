from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ap_tree.evaluation.sharpe import sharpe_ratio


@dataclass
class TestResult:
    sharpe: float
    n_selected: int


def evaluate_test_returns(returns: pd.DataFrame, weights) -> TestResult:
    score = sharpe_ratio(returns=returns, weights=weights)
    n_selected = int((abs(weights) > 1e-6).sum())
    return TestResult(sharpe=score, n_selected=n_selected)
