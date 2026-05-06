import pandas as pd

from ap_tree.data.preprocess import align_lagged_characteristics


def test_align_lagged_characteristics():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-31", "2020-02-29", "2020-01-31", "2020-02-29"]),
            "stock_id": [1, 1, 2, 2],
            "return": [0.01, 0.02, 0.03, 0.04],
            "size": [10, 11, 20, 21],
            "bm": [1.0, 1.1, 2.0, 2.1],
        }
    )

    result = align_lagged_characteristics(df, characteristics=["size", "bm"])
    assert result.lagged_characteristics == ["size_lag", "bm_lag"]
    assert len(result.frame) == 2
