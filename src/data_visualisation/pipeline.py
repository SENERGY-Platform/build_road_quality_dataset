# Copyright (c) 2026 InfAI (CC SES)
"""Runs the steps in order and writes the sample with a summary of what each step removed."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_visualisation import config
from src.data_visualisation.area import on_car_roads, outside_excluded_areas, within_radius
from src.data_visualisation.inference import add_labels, load_winner_model, winner_run_id
from src.data_visualisation.junctions import load_junctions
from src.data_visualisation.privacy import anonymise, cut_at_junctions, thin_to_single_pass
from src.data_visualisation.readings import keep_moving, load_car_readings


def build_visualisation_sample(settings: config.SampleConfig = config.SampleConfig(),
                               paths: config.SamplePaths = config.SamplePaths()) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return the published sample and the number of readings left after each step.

    Trips are cut first, on all car readings including slow ones, because a trip's true start and end
    are often below the speed threshold or outside the radius. The density is capped on the readings
    that would otherwise be published. Excluded areas are removed after it, so the readings kept
    elsewhere do not depend on them.
    """
    rows_after_step: dict[str, int] = {}

    def _step(name: str, kept_readings: pd.DataFrame) -> pd.DataFrame:
        rows_after_step[name] = len(kept_readings)
        return kept_readings

    readings = _step("car_readings", load_car_readings(paths.raw_dir))
    junctions = load_junctions(paths.payload_dir)
    readings = _step("cut_at_junctions", cut_at_junctions(readings, junctions, settings.junction_min_m,
                                                          settings.junction_snap_m, settings.trip_gap_s))
    readings = _step("moving", keep_moving(readings))
    readings = _step("within_radius", within_radius(readings, settings.centre_lat, settings.centre_lon,
                                                    settings.radius_km))
    readings = _step("on_car_roads", on_car_roads(readings, paths.road_locations, settings.max_road_distance_m))
    readings = _step("single_pass", thin_to_single_pass(readings, settings.cell_m,
                                                        np.random.default_rng(settings.seed)))
    readings = _step("outside_excluded_areas", outside_excluded_areas(readings, paths.excluded_areas))
    labelled_readings = add_labels(readings, load_winner_model(paths.winner_model), settings.label_decimals)
    sample = anonymise(labelled_readings, settings.coordinate_decimals)
    return sample, rows_after_step


def write_sample(sample: pd.DataFrame, rows_after_step: dict[str, int], settings: config.SampleConfig,
                 paths: config.SamplePaths = config.SamplePaths()) -> list[Path]:
    """Write the sample once per language in COLUMN_NAMES and a JSON summary of model, settings and row counts.

    The CSVs differ only in their column names. Returns the paths of the CSVs, then of the summary.
    """
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    written_files = []
    for language, column_names in config.COLUMN_NAMES.items():
        sample_file = paths.output_dir / config.SAMPLE_FILE.format(language=language)
        sample.rename(columns=column_names).to_csv(sample_file, index=False)
        written_files.append(sample_file)

    summary_file = paths.output_dir / config.SUMMARY_FILE
    summary = {"winner_run_id": winner_run_id(paths.winner_model), "settings": asdict(settings),
               "rows_after_step": rows_after_step}
    summary_file.write_text(json.dumps(summary, indent=2) + "\n")
    written_files.append(summary_file)
    return written_files
