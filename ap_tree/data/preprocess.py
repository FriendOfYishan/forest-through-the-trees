from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class PreprocessResult:
    frame: pd.DataFrame
    lagged_characteristics: list[str]


def align_lagged_characteristics(
    df: pd.DataFrame,
    characteristics: Iterable[str],
    stock_col: str = "stock_id",
    date_col: str = "date",
    return_col: str = "return",
    standardize: bool = False,
) -> PreprocessResult:
    """Align X_{t-1} with R_t and drop rows with incomplete data."""
    characteristics = list(characteristics)
    missing = [col for col in [stock_col, date_col, return_col, *characteristics] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing preprocessing columns: {missing}")

    frame = df.sort_values([stock_col, date_col]).copy()
    lagged = []

    for col in characteristics:
        lagged_col = f"{col}_lag"
        frame[lagged_col] = frame.groupby(stock_col, sort=False)[col].shift(1)
        lagged.append(lagged_col)

    keep_cols = [return_col, *lagged]
    frame = frame.dropna(subset=keep_cols).copy()

    if standardize:
        frame[lagged] = (
            frame.groupby(date_col, sort=False)[lagged]
            .transform(lambda x: (x - x.mean()) / x.std(ddof=0) if (x.std(ddof=0) > 0).all() else 0.0)
        )

    return PreprocessResult(frame=frame, lagged_characteristics=lagged)
