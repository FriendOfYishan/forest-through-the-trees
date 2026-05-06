from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {"date", "stock_id", "return"}


def load_panel_csv(path: str | Path, parse_dates: bool = True) -> pd.DataFrame:
    """Load stock panel data in long format."""
    csv_path = Path(path)
    df = pd.read_csv(csv_path)
    if parse_dates and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df
