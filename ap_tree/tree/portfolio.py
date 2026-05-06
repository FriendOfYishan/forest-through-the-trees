from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from ap_tree.tree.build_tree import TreeNode, node_weight


@dataclass
class PortfolioFrame:
    returns: pd.DataFrame
    counts: pd.DataFrame


def apply_node_filter(
    df: pd.DataFrame,
    node: TreeNode,
    quantile: float = 0.5,
) -> pd.DataFrame:
    """Apply sequential conditional splits within a single cross-section date."""
    subset = df
    for split in node.splits:
        threshold = subset[split.characteristic].quantile(quantile)
        if split.direction == "low":
            subset = subset.loc[subset[split.characteristic] <= threshold]
        else:
            subset = subset.loc[subset[split.characteristic] > threshold]
        if subset.empty:
            break
    return subset


def compute_portfolio_return(
    df: pd.DataFrame,
    node: TreeNode,
    return_col: str = "return",
    quantile: float = 0.5,
) -> tuple[float, int]:
    subset = apply_node_filter(df, node=node, quantile=quantile)
    if subset.empty:
        return np.nan, 0
    return float(subset[return_col].mean()), int(len(subset))


def build_return_matrix(
    df: pd.DataFrame,
    nodes: Iterable[TreeNode],
    date_col: str = "date",
    return_col: str = "return",
    quantile: float = 0.5,
    apply_depth_weight: bool = True,
) -> PortfolioFrame:
    """Build T x N matrix of node returns for all dates."""
    nodes = list(nodes)
    returns: list[list[float]] = []
    counts: list[list[int]] = []
    index: list[pd.Timestamp] = []

    for date, cross_section in df.groupby(date_col, sort=True):
        row_returns: list[float] = []
        row_counts: list[int] = []
        for node in nodes:
            raw_return, count = compute_portfolio_return(
                cross_section,
                node=node,
                return_col=return_col,
                quantile=quantile,
            )
            scaled_return = raw_return * node_weight(node) if apply_depth_weight and np.isfinite(raw_return) else raw_return
            row_returns.append(scaled_return)
            row_counts.append(count)
        index.append(pd.Timestamp(date))  # type: ignore[arg-type]
        returns.append(row_returns)
        counts.append(row_counts)

    columns = [node.name for node in nodes]
    returns_df = pd.DataFrame(returns, index=index, columns=columns)
    counts_df = pd.DataFrame(counts, index=index, columns=columns)
    return PortfolioFrame(returns=returns_df, counts=counts_df)
