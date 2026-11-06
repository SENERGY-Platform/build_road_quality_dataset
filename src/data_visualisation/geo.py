# Copyright (c) 2026 InfAI (CC SES)
"""Vectorised great-circle distance."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def distance_m(lat, lon, lat0, lon0) -> np.ndarray:
    """Haversine distance in metres between points (lat, lon) and (lat0, lon0), all in degrees.

    Arguments broadcast, so one reference point can be compared with many points.
    """
    lat_rad, lon_rad, lat0_rad, lon0_rad = (np.radians(np.asarray(degrees, dtype=float))
                                            for degrees in (lat, lon, lat0, lon0))
    haversine_of_central_angle = (np.sin((lat_rad - lat0_rad) / 2) ** 2
                                  + np.cos(lat_rad) * np.cos(lat0_rad) * np.sin((lon_rad - lon0_rad) / 2) ** 2)
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(haversine_of_central_angle))
