from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ap_tree.data.preprocess import align_lagged_characteristics
from ap_tree.sdf.mean_variance import estimate_moments
from ap_tree.sdf.optimization import OptimizationResult, solve_elastic_net_mean_variance
from ap_tree.tree.build_tree import TreeNode, build_ap_tree_nodes
from ap_tree.tree.portfolio import PortfolioFrame, build_return_matrix


@dataclass
class TrainArtifacts:
    nodes: list[TreeNode]
    portfolio_frame: PortfolioFrame
    optimization: OptimizationResult


def transform_with_nodes(
    df: pd.DataFrame,
    nodes: list[TreeNode],
    characteristics: list[str],
    standardize: bool = False,
    quantile: float = 0.5,
) -> PortfolioFrame:
    prep = align_lagged_characteristics(
        df=df,
        characteristics=characteristics,
        standardize=standardize,
    )
    return build_return_matrix(
        df=prep.frame,
        nodes=nodes,
        quantile=quantile,
    )


def train_ap_tree(
    df: pd.DataFrame,
    characteristics: list[str],
    depth: int,
    lambda1: float,
    lambda2: float,
    target_return: float,
    standardize: bool = False,
    quantile: float = 0.5,
    allow_reuse: bool = True,
    long_only: bool = False,
) -> TrainArtifacts:
    prep = align_lagged_characteristics(df=df, characteristics=characteristics, standardize=standardize)
    nodes = build_ap_tree_nodes(
        characteristics=prep.lagged_characteristics,
        depth=depth,
        allow_reuse=allow_reuse,
    )
    portfolio_frame = build_return_matrix(
        df=prep.frame,
        nodes=nodes,
        quantile=quantile,
    )
    mu, sigma = estimate_moments(portfolio_frame.returns)
    optimization = solve_elastic_net_mean_variance(
        mu=mu,
        sigma=sigma,
        lambda1=lambda1,
        lambda2=lambda2,
        target_return=target_return,
        long_only=long_only,
    )
    return TrainArtifacts(nodes=nodes, portfolio_frame=portfolio_frame, optimization=optimization)
