# Copyright (c) 2026 InfAI (CC SES)
"""Privacy steps: reduce the readings to the published columns."""

from __future__ import annotations

import pandas as pd

from src.data_visualisation.config import OUTPUT_COLUMNS


def anonymise(readings: pd.DataFrame, decimals: int) -> pd.DataFrame:
    """Keep only date and rounded position; sort so the row order no longer follows the drives.

    The time of day is dropped, the date stays to show when the road was driven. Rows are sorted by
    date and position. Sorting instead of shuffling keeps the output reproducible without a seed to
    invert.
    """
    published = pd.DataFrame({
        "date": readings["timestamp"].dt.strftime("%Y-%m-%d"),
        "latitude": readings["latitude"].round(decimals),
        "longitude": readings["longitude"].round(decimals),
    })
    sort_order = ["date", "latitude", "longitude"]
    # Dropping the old index removes the last trace of the order in which the readings were taken.
    sorted_rows = published.sort_values(sort_order).reset_index(drop=True)
    return sorted_rows[OUTPUT_COLUMNS]
