from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from ap_tree.data.load_data import load_panel_csv
from ap_tree.pipeline.split import split_panel_by_date
from ap_tree.pipeline.test import evaluate_test_returns
from ap_tree.pipeline.train import train_ap_tree, transform_with_nodes
from ap_tree.pipeline.validate import tune_hyperparameters


def main(config_path: str = "config.yaml") -> None:
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    raw = load_panel_csv(config["data"]["input_path"])
    split = split_panel_by_date(
        df=raw,
        train_end=config["split"]["train_end"],
        val_end=config["split"]["val_end"],
        date_col=config["data"]["date_col"],
    )

    validation = tune_hyperparameters(
        train_df=split.train,
        val_df=split.validation,
        characteristics=config["model"]["characteristics"],
        depth=config["model"]["depth"],
        lambda1_grid=config["validation"]["lambda1_grid"],
        lambda2_grid=config["validation"]["lambda2_grid"],
        target_return_grid=config["validation"]["target_return_grid"],
        standardize=config["model"]["standardize"],
        quantile=config["model"]["quantile"],
        allow_reuse=config["model"]["allow_reuse"],
        long_only=config["model"]["long_only"],
    )

    final_train = pd.concat([split.train, split.validation], axis=0, ignore_index=True)
    final_artifacts = train_ap_tree(
        df=final_train,
        characteristics=config["model"]["characteristics"],
        depth=config["model"]["depth"],
        lambda1=validation.best_params["lambda1"],
        lambda2=validation.best_params["lambda2"],
        target_return=validation.best_params["target_return"],
        standardize=config["model"]["standardize"],
        quantile=config["model"]["quantile"],
        allow_reuse=config["model"]["allow_reuse"],
        long_only=config["model"]["long_only"],
    )

    test_portfolios = transform_with_nodes(
        df=split.test,
        nodes=final_artifacts.nodes,
        characteristics=config["model"]["characteristics"],
        standardize=config["model"]["standardize"],
        quantile=config["model"]["quantile"],
    )
    test_result = evaluate_test_returns(
        returns=test_portfolios.returns,
        weights=final_artifacts.optimization.weights,
    )

    print("Best params:", validation.best_params)
    print("Validation Sharpe:", validation.best_score)
    print("Test Sharpe:", test_result.sharpe)
    print("Selected portfolios:", test_result.n_selected)


if __name__ == "__main__":
    main()
