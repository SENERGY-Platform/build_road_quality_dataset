# Copyright (c) 2026 InfAI (CC SES)
"""Vectorised great-circle distance and planar metre coordinates."""

from __future__ import annotations

import numpy as np
from pyproj import Transformer

EARTH_RADIUS_M = 6_371_000.0
# lon/lat -> metres in ETRS89 / UTM zone 33N, the projection the OSM pipeline uses for Leipzig
_TO_UTM = Transformer.from_crs("EPSG:4326", "EPSG:25833", always_xy=True)


def to_metres(lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """Planar (x, y) in metres for latitudes and longitudes in degrees."""
    # lists, because pyproj handles a one-element array as a scalar, which NumPy deprecates
    x, y = _TO_UTM.transform(np.asarray(lon, dtype=float).tolist(), np.asarray(lat, dtype=float).tolist())
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def distance_m(lat, lon, lat0, lon0) -> np.ndarray:
    """Haversine distance in metres between points (lat, lon) and (lat0, lon0), all in degrees.

    Arguments broadcast, so one reference point can be compared with many points.
    """
    lat_rad, lon_rad, lat0_rad, lon0_rad = (np.radians(np.asarray(degrees, dtype=float))
                                            for degrees in (lat, lon, lat0, lon0))
    haversine_of_central_angle = (np.sin((lat_rad - lat0_rad) / 2) ** 2
                                  + np.cos(lat_rad) * np.cos(lat0_rad) * np.sin((lon_rad - lon0_rad) / 2) ** 2)
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(haversine_of_central_angle))
