# Copyright (c) 2026 InfAI (CC SES)
"""Settings, input and output paths, and the output layout of the sample."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.ds_building.open_street_map_data.api.parameter_settings import MAX_POINT_DISTANCE_M

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OSM_STEPS_DIR = PROJECT_ROOT / "data" / "open_street_map" / "label_steps"

SAMPLE_FILE = "road_quality_points.csv"
SUMMARY_FILE = "road_quality_points_summary.json"
OUTPUT_COLUMNS = ["date", "latitude", "longitude"]

# (lat, lon) of Leipzig's market square in the historic city centre; the default centre of the sample area.
LEIPZIG_MARKET_SQUARE = (51.3405, 12.3747)


@dataclass(frozen=True)
class SampleConfig:
    """Settings that decide which readings end up in the sample.

    Attributes:
        centre_lat: Latitude of the centre of the sample area in degrees, by default Leipzig's market square.
        centre_lon: Longitude of the centre of the sample area in degrees, by default Leipzig's market square.
        radius_km: Readings farther than this from the centre are dropped.
        max_road_distance_m: Maximum distance to the nearest car-drivable OSM way.
        coordinate_decimals: Decimals kept for latitude and longitude (5 is about 1 m).
    """

    centre_lat: float = LEIPZIG_MARKET_SQUARE[0]
    centre_lon: float = LEIPZIG_MARKET_SQUARE[1]
    radius_km: float = 30.0
    max_road_distance_m: float = float(MAX_POINT_DISTANCE_M)
    coordinate_decimals: int = 5

    def __post_init__(self) -> None:
        must_be_positive = (self.radius_km, self.max_road_distance_m)
        if min(must_be_positive) <= 0:
            raise ValueError("Radius and road distance must be positive.")
        if self.max_road_distance_m > MAX_POINT_DISTANCE_M:
            raise ValueError(f"max_road_distance_m cannot exceed {MAX_POINT_DISTANCE_M} m: the OSM pipeline "
                             "only stores locations within that distance of a car-drivable way.")


@dataclass(frozen=True)
class SamplePaths:
    """Where the sample reads its inputs and writes its output.

    Attributes:
        raw_dir: Raw street measurements, as used by the dataset-building pipelines.
        road_locations: Locations with a car-drivable OSM way nearby, written by the OSM pipeline.
        output_dir: Folder the sample and its summary are written to.
    """

    raw_dir: Path = PROJECT_ROOT / "data" / "molewa" / "raw"
    road_locations: Path = OSM_STEPS_DIR / "labeled_location_data" / "labeled_locations.parquet"
    output_dir: Path = PROJECT_ROOT / "data" / "data_visualisation" / "output"
