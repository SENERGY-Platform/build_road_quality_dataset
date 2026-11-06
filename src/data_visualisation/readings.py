# Copyright (c) 2026 InfAI (CC SES)
"""Car readings from the raw street measurements, and the moving ones among them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ds_building.manual_labels.utils import load_data
from src.model_building.features.features import SPEED_COLUMN
from src.project_config import MIN_SPEED_KMH, VEHICLE_TYPE

# Raw column -> sample column. Everything else in the raw files (device hash, model, OS, ...) is never read.
RAW_COLUMNS = {"timestamp": "timestamp", "lat": "latitude", "lon": "longitude", SPEED_COLUMN: SPEED_COLUMN}
NUMERIC_COLUMNS = ["latitude", "longitude", SPEED_COLUMN]


def load_car_readings(raw_dir: Path) -> pd.DataFrame:
    """Readings of VEHICLE_TYPE from all CSVs in ``raw_dir``, reduced to time, position and speed.

    Rows with a missing or non-numeric value are dropped.
    """
    raw_readings = load_data(str(raw_dir))
    is_car_reading = raw_readings["vehicleType"] == VEHICLE_TYPE
    car_readings = raw_readings.loc[is_car_reading, list(RAW_COLUMNS)].rename(columns=RAW_COLUMNS)
    car_readings[NUMERIC_COLUMNS] = car_readings[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return car_readings.dropna(subset=NUMERIC_COLUMNS + ["timestamp"]).reset_index(drop=True)


def keep_moving(readings: pd.DataFrame) -> pd.DataFrame:
    """Readings faster than MIN_SPEED_KMH, the threshold the model was trained with."""
    return readings.loc[readings[SPEED_COLUMN] > MIN_SPEED_KMH]
