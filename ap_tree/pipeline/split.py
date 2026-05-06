from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class TimeSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def split_panel_by_date(
    df: pd.DataFrame,
    train_end: str,
    val_end: str,
    date_col: str = "date",
) -> TimeSplit:
    frame = df.copy()
    frame[date_col] = pd.to_datetime(frame[date_col])
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)

    train = frame.loc[frame[date_col] <= train_end_ts].copy()
    validation = frame.loc[(frame[date_col] > train_end_ts) & (frame[date_col] <= val_end_ts)].copy()
    test = frame.loc[frame[date_col] > val_end_ts].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("Train/validation/test split produced an empty partition.")

    return TimeSplit(train=train, validation=validation, test=test)
