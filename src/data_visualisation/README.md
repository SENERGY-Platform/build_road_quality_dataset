# Visualisation Sample

This package writes a sample of car readings on roads around Leipzig for map visualisations, for example in kepler.gl.
It publishes one point per measurement.
Aggregating points, for example into hexagons, is left to the visualisation tool.

## Entry Point

Run from the repository root:

```bash
uv run python -m src.data_visualisation
```

The settings live in `SampleConfig` and the input and output paths in `SamplePaths`, both in `config.py`. Every field of the two is also a command-line option of the same name, for example `--centre-lat LAT --centre-lon LON`, `--radius-km 20` or `--raw-dir DIR`. `--help` lists all options with their descriptions and defaults.

## Inputs

The package reads the existing inputs in place and copies nothing. Each input is a field of `SamplePaths`:

- `raw_dir`, `data/molewa/raw/`: raw street measurements, as used by the dataset-building pipelines.
- `road_locations`, `data/open_street_map/label_steps/labeled_location_data/labeled_locations.parquet`: crawled locations with a car-drivable OSM way nearby, written by the OSM pipeline.

## Steps

`pipeline.build_visualisation_sample` runs the steps in this order and counts the readings left after each one:

| Step | Function | Count key | What it does |
|---|---|---|---|
| 1 | `readings.load_car_readings` | `car_readings` | Reads all raw CSVs and keeps car readings. Only timestamp, position and speed are kept. |
| 2 | `readings.keep_moving` | `moving` | Keeps readings faster than `MIN_SPEED_KMH`, the threshold used for training. |
| 3 | `area.within_radius` | `within_radius` | Keeps readings within `radius_km` of the centre `centre_lat`, `centre_lon`, by default Leipzig's market square. |
| 4 | `area.on_car_roads` | `on_car_roads` | Keeps readings with a car-drivable OSM way within `max_road_distance_m` (see below). |
| 5 | `privacy.anonymise` | – | Reduces the readings to the published columns and sorts them by date and position. |

`pipeline.write_sample` then writes the output files.

### On-Road Filter

`labeled_locations.parquet` lists every crawled raw location that has a car-drivable OSM way within `MAX_POINT_DISTANCE_M` (6 m), together with that way's distance. The car-drivable way types are listed in `HIGHWAY_ALLOWED_CAR_STREETS`.

- **What is removed.** Readings inside buildings, in courtyards, on parking lots or on footpaths away from roads have no entry in that file, so they are removed.
- **What is kept.** A footway right next to a road stays in, because there the offset is GPS noise.
- **Tighter limit.** `max_road_distance_m` can make the limit tighter, but not looser.
- **New raw files.** Readings at locations that were never crawled are removed as well. Run the OSM crawl for new raw files first.

## Output

The output is written to `output_dir`, by default `data/data_visualisation/output/`.

`road_quality_points.csv` holds one row per published reading:

| Column | Meaning |
|---|---|
| `date` | Day of the measurement (`YYYY-MM-DD`). The time of day is removed. |
| `latitude`, `longitude` | Position, rounded to `coordinate_decimals` (5 decimals, about 1 m). |

The rows are sorted by date and position, so their order no longer follows the drives. Sorting keeps the output reproducible, and there is no seed that could be used to undo it.

`road_quality_points_summary.json` records:

- the settings used;
- the readings left after each step.

## Limitations

- Within the radius, almost all readings come from two devices. The covered roads still show where those drivers went.
- Trip starts and ends are published as driven, so they can point at homes and workplaces. Do not publish the sample in this state.
