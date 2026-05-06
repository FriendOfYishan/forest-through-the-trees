from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import pandas as pd

from ap_tree.evaluation.sharpe import sharpe_ratio
from ap_tree.pipeline.train import TrainArtifacts, train_ap_tree, transform_with_nodes


@dataclass
class ValidationResult:
    best_score: float
    best_params: dict[str, float]
    best_artifacts: TrainArtifacts


def tune_hyperparameters(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    characteristics: list[str],
    depth: int,
    lambda1_grid: list[float],
    lambda2_grid: list[float],
    target_return_grid: list[float],
    standardize: bool = False,
    quantile: float = 0.5,
    allow_reuse: bool = True,
    long_only: bool = False,
) -> ValidationResult:
    best_score = float("-inf")
    best_params: dict[str, float] | None = None
    best_artifacts: TrainArtifacts | None = None

    for lambda1, lambda2, target_return in product(lambda1_grid, lambda2_grid, target_return_grid):
        artifacts = train_ap_tree(
            df=train_df,
            characteristics=characteristics,
            depth=depth,
            lambda1=lambda1,
            lambda2=lambda2,
            target_return=target_return,
            standardize=standardize,
            quantile=quantile,
            allow_reuse=allow_reuse,
            long_only=long_only,
        )

        val_portfolios = transform_with_nodes(
            df=val_df,
            nodes=artifacts.nodes,
            characteristics=characteristics,
            standardize=standardize,
            quantile=quantile,
        )
        score = sharpe_ratio(val_portfolios.returns, artifacts.optimization.weights)
        if score > best_score:
            best_score = score
            best_params = {
                "lambda1": lambda1,
                "lambda2": lambda2,
                "target_return": target_return,
            }
            best_artifacts = artifacts

    if best_params is None or best_artifacts is None:
        raise RuntimeError("Validation could not select any hyperparameters.")

    return ValidationResult(best_score=best_score, best_params=best_params, best_artifacts=best_artifacts)
