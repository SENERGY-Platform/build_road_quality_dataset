# Copyright (c) 2026 InfAI (CC SES)
"""Readings within the radius around the centre and on car-drivable roads."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_visualisation.geo import distance_m


def within_radius(readings: pd.DataFrame, lat: float, lon: float, radius_km: float) -> pd.DataFrame:
    """Readings at most ``radius_km`` from (lat, lon)."""
    return readings.loc[distance_m(readings["latitude"], readings["longitude"], lat, lon) <= radius_km * 1000]


def on_car_roads(readings: pd.DataFrame, road_locations: Path, max_distance_m: float) -> pd.DataFrame:
    """Readings whose location has a car-drivable OSM way within ``max_distance_m``.

    ``road_locations`` is the OSM pipeline's ``labeled_locations.parquet``: one row per crawled raw
    location with a car-drivable way within MAX_POINT_DISTANCE_M, and that way's distance. Readings in
    buildings, courtyards, on parking lots or on footpaths away from roads have no row and are dropped.
    So are readings at locations that were never crawled; crawl new raw files first.
    """
    crawled_locations = pd.read_parquet(road_locations, columns=["lat", "lon", "distance"])
    near_a_road = crawled_locations.loc[crawled_locations["distance"] <= max_distance_m, ["lat", "lon"]]
    # The OSM pipeline crawled the raw coordinates, so a reading matches its location exactly.
    road_coordinates = pd.MultiIndex.from_frame(near_a_road, names=["latitude", "longitude"])
    reading_coordinates = pd.MultiIndex.from_frame(readings[["latitude", "longitude"]])
    return readings.loc[reading_coordinates.isin(road_coordinates)]
