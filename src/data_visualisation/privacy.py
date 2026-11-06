# Copyright (c) 2026 InfAI (CC SES)
"""Privacy steps: cut trip ends back to junctions, cap the point density, reduce to the published columns."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.data_visualisation.config import OUTPUT_COLUMNS
from src.data_visualisation.geo import to_metres


def trip_ids(readings: pd.DataFrame, gap_s: float) -> pd.Series:
    """Trip number (1, 2, ...) per reading, indexed like ``readings``.

    A trip starts at a device's first reading and after every pause longer than ``gap_s`` seconds.
    """
    readings_by_device_and_time = readings.sort_values(["device", "timestamp"])
    time_since_previous_reading = readings_by_device_and_time.groupby("device")["timestamp"].diff()
    seconds_since_previous_reading = time_since_previous_reading.dt.total_seconds()

    first_reading_of_device = seconds_since_previous_reading.isna()
    starts_a_trip = first_reading_of_device | (seconds_since_previous_reading > gap_s)
    # Counting the trip starts seen so far gives every reading the number of the trip it belongs to.
    trip_number = starts_a_trip.cumsum()
    return trip_number.reindex(readings.index)


def cut_at_junctions(readings: pd.DataFrame, junctions: np.ndarray, min_m: float, snap_m: float,
                     gap_s: float) -> pd.DataFrame:
    """Keep each trip only from its first to its last street junction.

    Trips mostly start and end at homes and workplaces. Cutting a trip back to the junction where its
    route joins the street network leaves the street of the trip end uncovered, like any street nobody
    drove, instead of leaving a gap that points at it. Only the trip's own readings go, so other trips
    through the same streets keep theirs.

    A junction counts only ``min_m`` or more along the trip from its start or end, so a trip from a
    corner house still loses its first metres. A reading within ``snap_m`` of a junction passes it.
    Trips that pass no such junction are dropped whole.
    """
    in_trip_order = readings.assign(trip=trip_ids(readings, gap_s)).sort_values(["trip", "timestamp"])
    trip = in_trip_order["trip"]
    reading_x, reading_y = to_metres(in_trip_order["latitude"], in_trip_order["longitude"])

    # Which readings pass a junction? The tree returns inf where no junction lies within snap_m.
    junction_x, junction_y = to_metres(junctions[:, 0], junctions[:, 1])
    junction_tree = cKDTree(np.column_stack([junction_x, junction_y]))
    distance_to_nearest_junction, _ = junction_tree.query(np.column_stack([reading_x, reading_y]),
                                                          distance_upper_bound=snap_m)
    passes_junction = distance_to_nearest_junction <= snap_m

    # How far has each reading come since the start of its trip, and how far is it from the trip's end?
    metres_from_previous_reading = np.hypot(np.diff(reading_x, prepend=reading_x[:1]),
                                            np.diff(reading_y, prepend=reading_y[:1]))
    first_reading_of_trip = trip.ne(trip.shift()).to_numpy()
    metres_from_previous_reading[first_reading_of_trip] = 0.0   # not the distance from the previous trip
    metres_from_trip_start = pd.Series(metres_from_previous_reading, index=in_trip_order.index).groupby(trip).cumsum()
    trip_length = metres_from_trip_start.groupby(trip).transform("max")
    metres_to_trip_end = trip_length - metres_from_trip_start

    # Per trip, where along it lie the first and the last junction that are min_m away from its ends?
    may_start_the_trip = passes_junction & (metres_from_trip_start >= min_m)
    may_end_the_trip = passes_junction & (metres_to_trip_end >= min_m)
    first_junction_at = metres_from_trip_start.where(may_start_the_trip).groupby(trip).transform("min")
    last_junction_at = metres_from_trip_start.where(may_end_the_trip).groupby(trip).transform("max")

    # Trips without such a junction get NaN here, and every comparison with NaN is False.
    between_the_junctions = (metres_from_trip_start >= first_junction_at) & (metres_from_trip_start <= last_junction_at)
    return readings.loc[in_trip_order.index[between_the_junctions.to_numpy()]]


def thin_to_single_pass(readings: pd.DataFrame, cell_m: float, rng: np.random.Generator) -> pd.DataFrame:
    """Keep one random reading per ``cell_m`` grid cell, so every road looks driven once at an even pace.

    Otherwise stops, slow manoeuvring and often-driven streets stand out as denser lines.
    """
    reading_x, reading_y = to_metres(readings["latitude"], readings["longitude"])
    grid_cell = pd.DataFrame({"column": np.floor(reading_x / cell_m), "row": np.floor(reading_y / cell_m)},
                             index=readings.index)
    # After shuffling, the first reading of each cell is a random one.
    shuffled_grid_cell = grid_cell.sample(frac=1, random_state=rng)
    one_reading_per_cell = shuffled_grid_cell.groupby(["column", "row"]).head(1).index
    return readings.loc[one_reading_per_cell]


def anonymise(readings: pd.DataFrame, decimals: int) -> pd.DataFrame:
    """Keep only date, rounded position and the two labels; sort so the row order no longer follows the drives.

    Device and time of day are dropped, the date stays to show when the road was in that state. Rows are
    sorted by class from good to bad, then by date and position. Map tools such as kepler.gl draw points
    in row order, so overlapping bad points stay on top when zoomed out. Sorting instead of shuffling
    keeps the output reproducible without a seed to invert.
    """
    published = pd.DataFrame({
        "date": readings["timestamp"].dt.strftime("%Y-%m-%d"),
        "latitude": readings["latitude"].round(decimals),
        "longitude": readings["longitude"].round(decimals),
        "label_continuous": readings["label_continuous"],
        "label_discrete": readings["label_discrete"],
    })
    sort_order = ["label_discrete", "date", "latitude", "longitude"]
    # Dropping the old index removes the last trace of the order in which the readings were taken.
    sorted_rows = published.sort_values(sort_order).reset_index(drop=True)
    return sorted_rows[OUTPUT_COLUMNS]
