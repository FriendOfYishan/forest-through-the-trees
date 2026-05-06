import pandas as pd

from ap_tree.pipeline.split import split_panel_by_date


def test_split_panel_by_date():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-31", "2020-06-30", "2021-01-31"]),
            "stock_id": [1, 1, 1],
            "return": [0.01, 0.02, 0.03],
        }
    )
    split = split_panel_by_date(df, train_end="2020-01-31", val_end="2020-12-31")
    assert len(split.train) == 1
    assert len(split.validation) == 1
    assert len(split.test) == 1
