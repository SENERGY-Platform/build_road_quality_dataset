# Visualisation Sample

This package writes an anonymised sample of road-quality labels for map visualisations, for example in kepler.gl.
It predicts the label of single street measurements with the winning model of the model study and publishes one point per measurement.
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
- `payload_dir`, `data/open_street_map/label_steps/raw_api_data/payloads/`: Overpass responses saved by the OSM pipeline, used for the street junctions.
- `excluded_areas`, `data/data_visualisation/input/excluded_areas.geojson`: areas never to publish, see below.
- `winner_model`, `data/analytics/input/winner_model/`: the logged MLflow package of the winning configuration (XGBoost).

## Steps

`pipeline.build_visualisation_sample` runs the steps in this order and counts the readings left after each one:

| Step | Function | Count key | What it does |
|---|---|---|---|
| 1 | `readings.load_car_readings` | `car_readings` | Reads all raw CSVs and keeps car readings. Only device, timestamp, position, vibration and speed are kept. |
| 2 | `privacy.cut_at_junctions` | `cut_at_junctions` | Keeps each trip only between its first and last street junction (see below). |
| 3 | `readings.keep_moving` | `moving` | Keeps readings faster than `MIN_SPEED_KMH`, the threshold used for training. |
| 4 | `area.within_radius` | `within_radius` | Keeps readings within `radius_km` of the centre `centre_lat`, `centre_lon`, by default Leipzig's market square. |
| 5 | `area.on_car_roads` | `on_car_roads` | Keeps readings with a car-drivable OSM way within `max_road_distance_m` (see below). |
| 6 | `privacy.thin_to_single_pass` | `single_pass` | Keeps one random reading per `cell_m` grid cell (see below). |
| 7 | `area.outside_excluded_areas` | `outside_excluded_areas` | Drops readings inside the polygons of `excluded_areas.geojson` (see below). |
| 8 | `inference.add_labels` | – | Computes the score features, predicts `label_continuous` and rounds it to `label_decimals`, then derives `label_discrete` from the rounded value. |
| 9 | `privacy.anonymise` | – | Reduces the readings to the published columns and sorts them from good to bad. |

`pipeline.write_sample` then writes the output files.

Trips are cut before the speed and area filters, because a trip's real start and end are often below the speed threshold or outside the radius.
Excluded areas are removed after the density cap, so the readings kept elsewhere do not depend on them.

### Cutting Trips at Junctions

The start and end points of trips mostly reveal homes and workplaces.

- **Why not zones around trip ends.** Removing every reading within a radius of a trip end leaves a gap in otherwise covered streets, and the trip end sits in its middle. Such gaps can be found by eye and by algorithm.
- **Trips.** A trip is a sequence of readings from one device with no pause longer than `trip_gap_s` (300 s). Readings without a device hash count as one device.
- **Junctions.** `junctions.load_junctions` finds every point where at least three street arms meet, from the saved Overpass payloads. Way types in `JUNCTION_HIGHWAYS` count as streets. Driveways and parking aisles (`service`) and field tracks do not.
- **The cut.** Each trip keeps its readings from the first junction it passes to the last one.
  - A junction counts only `junction_min_m` or more along the trip from its start or end, so a trip from a corner house still loses its first metres.
  - A reading within `junction_snap_m` (10 m) of a junction passes it.
  - Trips that pass no such junction are dropped whole.
- **No gaps.** Only the trip's own readings are removed, so other trips through the same streets keep theirs. The street of a trip end stays uncovered up to the next junction, like any street nobody drove.

### Excluded Areas

Some streets stay too telling even after the junction cut, for example the streets around a driver's home. `excluded_areas.geojson` lists them as polygons, and every reading inside a polygon or on its border is dropped.

- **Format.** A GeoJSON `FeatureCollection` of `Polygon` or `MultiPolygon` features in longitude and latitude (WGS 84). A `name` property helps to keep track of the areas and is otherwise ignored. A rectangle is a polygon with four corners.
- **Kept out of git.** The file points at the places it protects, so it lives in the git-ignored `data/` folder and is never committed. Do not copy its coordinates into code, docs or commit messages.
- **Required.** The pipeline stops if the file is missing, because a sample written without it would publish those places. To exclude nothing, write `{"type": "FeatureCollection", "features": []}` to it.
- **Checking and editing.** Load the file in kepler.gl next to the sample to see the areas, or draw and export polygons with a GeoJSON editor such as geojson.io.
- **Corridors.** For a street section, a corridor of about 12 m on each side of the street axis, from junction to junction, removes the section without touching the neighbouring blocks.

### Density Cap

`thin_to_single_pass` keeps one random reading per `cell_m` grid cell, in metres in UTM zone 33N.

- Every road then looks as if it was driven once at an even pace.
- Stops, slow manoeuvring and frequently driven streets otherwise stand out as denser lines.
- The choice is seeded with `seed`, so the output is reproducible. Knowing the seed reveals nothing without the raw data.

### On-Road Filter

`labeled_locations.parquet` lists every crawled raw location that has a car-drivable OSM way within `MAX_POINT_DISTANCE_M` (6 m), together with that way's distance. The car-drivable way types are listed in `HIGHWAY_ALLOWED_CAR_STREETS`.

- **What is removed.** Readings inside buildings, in courtyards, on parking lots or on footpaths away from roads have no entry in that file, so they are removed.
- **What is kept.** A footway right next to a road stays in, because there the offset is GPS noise.
- **Tighter limit.** `max_road_distance_m` can make the limit tighter, but not looser.
- **New raw files.** Readings at locations that were never crawled are removed as well. Run the OSM crawl for new raw files first.

## Output

The output is written to `output_dir`, by default `data/data_visualisation/output/`.

`road_quality_points_en.csv` and `road_quality_points_de.csv` hold the same rows, one per published reading, with English and German column names:

| Column (`en`) | Column (`de`) | Meaning |
|---|---|---|
| `date` | `Datum` | Day of the measurement (`YYYY-MM-DD`). The time of day is removed. |
| `latitude`, `longitude` | `Breitengrad`, `Längengrad` | Position, rounded to `coordinate_decimals` (5 decimals, about 1 m). |
| `label_continuous` | `Kontinuierliches Label` | Regression output of the winning model, rounded to `label_decimals` (3 decimals). It can lie slightly outside 0 to 2. |
| `label_discrete` | `Diskretes Label` | Class from the rounded `label_continuous` with the evaluation thresholds: `0` good (< 0.5), `1` medium (< 1.5), `2` bad. A prediction just below a threshold, such as 0.4997, is published as 0.5 and therefore as the higher class. |

- **Column names.** `COLUMN_NAMES` in `config.py` maps every published column to its name per language. A language added there gets its own file, `road_quality_points_<language>.csv`.
- **Same format.** Only the column names differ. Both files are UTF-8 and use commas as separators and points as decimal marks, so map tools read them alike.
- **kepler.gl.** kepler.gl places points by itself only for English coordinate names such as `latitude` and `longitude`. For the German file, pick `Breitengrad` and `Längengrad` in the point layer by hand.

The rows are sorted by class from good to bad, then by date and position, so their order no longer follows the drives.

- **Drawing order.** Map tools such as kepler.gl draw points in row order. Where points overlap when zoomed out, bad lies on top of medium, and medium on top of good.
- **Sorting, not shuffling.** Sorting keeps the output reproducible, and there is no seed that could be used to undo it.

`road_quality_points_summary.json` records:

- the MLflow run id of the model;
- the settings used;
- the readings left after each step.

## Limitations

- Many sample readings were part of the winner's training data, so the map looks better than the model's held-out performance. Use the model study for accuracy claims, not this sample.
- Within the radius, almost all readings come from two devices. The covered roads still show where those drivers went.
- Where coverage of a street begins at a junction, a trip end can be narrowed down to the streets branching off there. That is a neighbourhood, not an address.
- Junctions are only known near crawled locations, because the payloads hold the ways around those locations only.
