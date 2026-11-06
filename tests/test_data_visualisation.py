# Copyright (c) 2026 InfAI (CC SES)
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.data_visualisation import config
from src.data_visualisation.__main__ import parse_args
from src.data_visualisation.area import on_car_roads, outside_excluded_areas, within_radius
from src.data_visualisation.geo import distance_m
from src.data_visualisation.inference import add_labels
from src.data_visualisation.junctions import load_junctions
from src.data_visualisation.pipeline import build_visualisation_sample, write_sample
from src.data_visualisation.privacy import anonymise, cut_at_junctions, thin_to_single_pass, trip_ids

FEATURES = ["vibration_x", "vibration_y", "vibration_z", "speed", "vibration_magnitude",
            "score_mild", "score_standard", "score_strict"]
LAT0, LON0 = config.LEIPZIG_MARKET_SQUARE
STEP_LAT = 100 / 111_195   # about 100 m northwards


def _readings(device: str, start: str, n: int, lat0: float = LAT0, lon0: float = LON0) -> pd.DataFrame:
    """``n`` readings one second apart, driving north in 100 m steps."""
    return pd.DataFrame({
        "device": device, "timestamp": pd.date_range(start, periods=n, freq="1s"),
        "latitude": lat0 + STEP_LAT * np.arange(n), "longitude": lon0,
        "vibration_x": 1.0, "vibration_y": 2.0, "vibration_z": 10.0, "speed": 30.0,
    })


def _junctions_at(df: pd.DataFrame, rows: list[int]) -> np.ndarray:
    """Junctions at the positions of the given rows of ``df``."""
    return df.loc[rows, ["latitude", "longitude"]].to_numpy()


def _way(way_id: int, highway: str, points: list[tuple[float, float]]) -> dict:
    """One OSM way as returned by Overpass with ``out tags geom``."""
    return {"type": "way", "id": way_id, "tags": {"highway": highway},
            "geometry": [{"lat": lat, "lon": lon} for lat, lon in points]}


def _box(lat_min: float, lat_max: float, lon_min: float = LON0 - 0.001, lon_max: float = LON0 + 0.001) -> dict:
    """A GeoJSON polygon feature for a latitude/longitude rectangle."""
    ring = [[lon_min, lat_min], [lon_max, lat_min], [lon_max, lat_max], [lon_min, lat_max], [lon_min, lat_min]]
    return {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def _write_areas(path: Path, features: list[dict]) -> Path:
    """Write ``features`` as the GeoJSON FeatureCollection of excluded areas and return ``path``."""
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


def _tiny_model() -> XGBRegressor:
    """A small regressor that predicts all three classes, fitted with the features in reverse order."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.uniform(0, 1, size=(60, len(FEATURES))), columns=FEATURES[::-1])
    model = XGBRegressor(n_estimators=20, max_depth=2)
    model.fit(x, x["vibration_x"] * 2)
    return model


class DistanceTest(unittest.TestCase):
    def test_one_hundredth_degree_latitude_is_about_1112_metres(self):
        self.assertAlmostEqual(float(distance_m(LAT0 + 0.01, LON0, LAT0, LON0)), 1111.95, delta=0.5)


class AreaTest(unittest.TestCase):
    def test_within_radius_drops_readings_beyond_the_radius(self):
        df = _readings("a", "2025-07-01 10:00:00", 1, lat0=LAT0 + 0.3)   # about 33 km north
        df = pd.concat([_readings("a", "2025-07-01 10:00:00", 1), df], ignore_index=True)
        self.assertEqual(within_radius(df, LAT0, LON0, radius_km=30).index.tolist(), [0])

    def test_on_car_roads_keeps_only_listed_locations_within_the_distance(self):
        df = _readings("a", "2025-07-01 10:00:00", 3)
        roads = pd.DataFrame({"lat": df["latitude"][:2], "lon": df["longitude"][:2], "distance": [1.0, 5.0]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labeled_locations.parquet"
            roads.to_parquet(path)
            self.assertEqual(on_car_roads(df, path, max_distance_m=6).index.tolist(), [0, 1])
            self.assertEqual(on_car_roads(df, path, max_distance_m=4).index.tolist(), [0])

    def test_outside_excluded_areas_drops_readings_inside_or_on_the_border_of_a_polygon(self):
        df = _readings("a", "2025-07-01 10:00:00", 3)
        lat = df["latitude"]
        with tempfile.TemporaryDirectory() as tmp:
            areas = _write_areas(Path(tmp) / "excluded_areas.geojson",
                                 [_box(lat[1] - STEP_LAT / 4, lat[1] + STEP_LAT / 4),   # around reading 1
                                  _box(lat[2], lat[2] + STEP_LAT / 4)])                 # reading 2 on the border
            self.assertEqual(outside_excluded_areas(df, areas).index.tolist(), [0])

    def test_excluded_areas_file_is_required_and_may_be_empty(self):
        df = _readings("a", "2025-07-01 10:00:00", 3)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                outside_excluded_areas(df, Path(tmp) / "excluded_areas.geojson")
            areas = _write_areas(Path(tmp) / "excluded_areas.geojson", [])
            self.assertEqual(len(outside_excluded_areas(df, areas)), 3)

    def test_config_rejects_a_road_distance_beyond_the_osm_limit(self):
        with self.assertRaises(ValueError):
            config.SampleConfig(max_road_distance_m=10)


class JunctionTest(unittest.TestCase):
    def test_junctions_are_points_with_three_street_arms(self):
        a, b, c, d, e, f = [(LAT0 + i * STEP_LAT, LON0) for i in range(6)]
        ways = [_way(1, "residential", [a, b, c]), _way(2, "residential", [b, d]),   # T-junction at b
                _way(3, "residential", [c, e]),                                       # way 1 continues at c
                _way(4, "service", [c, f])]                                           # driveway at c
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "batch_1.json").write_text(json.dumps({"points": [], "elements": ways}))
            (Path(tmp) / "batch_2.json").write_text(json.dumps({"points": [], "elements": [ways[2]]}))   # repeated
            self.assertEqual(load_junctions(Path(tmp)).tolist(), [list(b)])


class TripCutTest(unittest.TestCase):
    def test_trip_ids_start_a_new_trip_per_device_and_after_a_long_pause(self):
        a = _readings("a", "2025-07-01 10:00:00", 2)
        later = _readings("a", "2025-07-01 10:10:00", 1)
        b = _readings("b", "2025-07-01 10:00:00", 1)
        df = pd.concat([a, later, b], ignore_index=True)
        self.assertEqual(trip_ids(df, gap_s=300).tolist(), [1, 1, 2, 3])

    def test_cut_keeps_each_trip_from_its_first_to_its_last_junction(self):
        trip = _readings("a", "2025-07-01 10:00:00", 31)   # 3 km northwards
        kept = cut_at_junctions(trip, _junctions_at(trip, [1, 3, 27, 29]), min_m=50, snap_m=10, gap_s=300)
        self.assertEqual(kept.index.tolist(), list(range(1, 30)))

    def test_cut_ignores_junctions_closer_than_the_minimum_distance_to_a_trip_end(self):
        trip = _readings("a", "2025-07-01 10:00:00", 31)
        kept = cut_at_junctions(trip, _junctions_at(trip, [1, 3, 27, 29]), min_m=150, snap_m=10, gap_s=300)
        self.assertEqual(kept.index.tolist(), list(range(3, 28)))

    def test_cut_drops_trips_that_pass_no_junction(self):
        trip = _readings("a", "2025-07-01 10:00:00", 31)
        kept = cut_at_junctions(trip, np.array([[LAT0 + 1.0, LON0]]), min_m=50, snap_m=10, gap_s=300)
        self.assertTrue(kept.empty)

    def test_cut_keeps_other_trips_passing_a_trip_start(self):
        home_trip = _readings("a", "2025-07-01 10:00:00", 31)
        passing = _readings("b", "2025-07-02 10:00:00", 31, lat0=LAT0 - 15 * STEP_LAT)   # passes the start of "a"
        df = pd.concat([home_trip, passing], ignore_index=True)
        kept = cut_at_junctions(df, _junctions_at(df, [1, 29, 32, 60]), min_m=50, snap_m=10, gap_s=300)
        self.assertNotIn(0, kept.index)    # start of "a"
        self.assertIn(46, kept.index)      # "b" at the same place


class PublishTest(unittest.TestCase):
    def test_thinning_keeps_one_reading_per_cell(self):
        stacked = _readings("a", "2025-07-01 10:00:00", 1).loc[[0] * 5]
        apart = _readings("a", "2025-07-01 10:01:00", 3).iloc[1:]
        df = pd.concat([stacked, apart], ignore_index=True)
        kept = thin_to_single_pass(df, cell_m=10, rng=np.random.default_rng(0))
        self.assertEqual(len(kept), 3)
        self.assertTrue({5, 6} <= set(kept.index))

    def test_anonymise_keeps_only_date_rounded_position_and_labels_in_sorted_order(self):
        df = _readings("a", "2025-07-01 23:59:58", 2).iloc[::-1]
        df = df.assign(label_continuous=[0.2, 0.3], label_discrete=[0, 0], latitude=df["latitude"] + 0.0000049)
        out = anonymise(df, decimals=5)
        self.assertEqual(out.columns.tolist(), config.OUTPUT_COLUMNS)
        self.assertEqual(out["date"].tolist(), ["2025-07-01", "2025-07-01"])
        self.assertEqual(out["latitude"].tolist(), sorted(np.round(df["latitude"], 5)))

    def test_every_language_names_every_published_column_once(self):
        for language, names in config.COLUMN_NAMES.items():
            with self.subTest(language=language):
                self.assertEqual(set(names), set(config.OUTPUT_COLUMNS))
                self.assertEqual(len(set(names.values())), len(config.OUTPUT_COLUMNS))

    def test_anonymise_puts_good_first_and_bad_last_so_bad_is_drawn_on_top(self):
        df = _readings("a", "2025-07-01 10:00:00", 3).assign(label_continuous=[1.7, 0.2, 1.0], label_discrete=[2, 0, 1])
        self.assertEqual(anonymise(df, decimals=5)["label_discrete"].tolist(), [0, 1, 2])


class InferenceTest(unittest.TestCase):
    def test_labels_use_model_feature_order_and_discrete_follows_continuous(self):
        rng = np.random.default_rng(2)
        df = _readings("a", "2025-07-01 10:00:00", 40).assign(vibration_x=rng.uniform(0, 1, 40))
        labelled = add_labels(df, _tiny_model(), decimals=3)
        expected = np.digitize(labelled["label_continuous"], [0.5, 1.5])
        self.assertEqual(labelled["label_discrete"].tolist(), expected.tolist())
        self.assertEqual(set(labelled["label_discrete"]), {0, 1, 2})

    def test_continuous_label_is_rounded_before_the_class_is_derived(self):
        model = _tiny_model()
        model.predict = lambda features: np.array([0.4996, 1.4994, 1.23456])
        labelled = add_labels(_readings("a", "2025-07-01 10:00:00", 3), model, decimals=3)
        self.assertEqual(labelled["label_continuous"].tolist(), [0.5, 1.499, 1.235])
        self.assertEqual(labelled["label_discrete"].tolist(), [1, 1, 1])


class PipelineTest(unittest.TestCase):
    def setUp(self):
        """Inputs for one 3 km car trip with junctions 100 m after its start and 100 m before its end.

        Reading 20 lies in an excluded area.
        """
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        car = _readings("hash", "2025-07-01 10:00:00", 31)
        car.loc[10, "speed"] = 1.0
        raw = car.rename(columns={"device": "deviceHash", "latitude": "lat", "longitude": "lon"})
        raw = pd.concat([raw.assign(vehicleType="Car", deviceModel="Pixel"),
                         raw.assign(vehicleType="Bike", deviceModel="Pixel")], ignore_index=True)
        (self.tmp / "raw").mkdir()
        raw.to_csv(self.tmp / "raw" / "street.csv", index=False)
        crawled = pd.read_csv(self.tmp / "raw" / "street.csv")[["lat", "lon"]]   # parsed like the OSM pipeline does
        crawled.assign(distance=1.0).to_parquet(self.tmp / "roads.parquet")
        points = list(zip(car["latitude"], car["longitude"]))
        side = (LAT0, LON0 + 0.001)
        ways = [_way(1, "primary", points), _way(2, "residential", [points[1], side]),
                _way(3, "residential", [points[29], side])]
        (self.tmp / "payloads").mkdir()
        (self.tmp / "payloads" / "batch.json").write_text(json.dumps({"points": [], "elements": ways}))
        lat20 = car.loc[20, "latitude"]
        self.areas = _write_areas(self.tmp / "excluded_areas.geojson", [_box(lat20 - STEP_LAT / 4, lat20 + STEP_LAT / 4)])
        self.model_dir = self.tmp / "model"
        (self.model_dir / "extra_files").mkdir(parents=True)
        _tiny_model().save_model(self.model_dir / "model.ubj")
        (self.model_dir / "extra_files" / "reproducibility.json").write_text(json.dumps({"best_trial_run_id": "run1"}))

    def test_sample_holds_moving_car_readings_between_the_junctions_and_writes_all_files(self):
        settings = config.SampleConfig()
        paths = config.SamplePaths(raw_dir=self.tmp / "raw", road_locations=self.tmp / "roads.parquet",
                                   payload_dir=self.tmp / "payloads", excluded_areas=self.areas,
                                   winner_model=self.model_dir, output_dir=self.tmp / "out")
        sample, counts = build_visualisation_sample(settings, paths)
        *csv_paths, summary_path = write_sample(sample, counts, settings, paths)
        self.assertEqual(counts["car_readings"], 31)
        self.assertEqual(counts["cut_at_junctions"], 29)
        self.assertEqual(counts["outside_excluded_areas"], counts["single_pass"] - 1)
        self.assertEqual(len(sample), 27)   # readings 1 to 29, one too slow, one excluded
        english, german = (pd.read_csv(path) for path in csv_paths)
        self.assertEqual([path.name for path in csv_paths], ["road_quality_points_en.csv", "road_quality_points_de.csv"])
        self.assertEqual(english.columns.tolist(), config.OUTPUT_COLUMNS)
        self.assertTrue(english["label_continuous"].equals(english["label_continuous"].round(settings.label_decimals)))
        self.assertEqual(german.columns.tolist(), [config.COLUMN_NAMES["de"][c] for c in config.OUTPUT_COLUMNS])
        self.assertTrue(german.set_axis(english.columns, axis=1).equals(english))
        summary = json.loads(summary_path.read_text())
        self.assertEqual(summary["rows_after_step"], counts)
        self.assertEqual(summary["winner_run_id"], "run1")


class CliTest(unittest.TestCase):
    def test_every_setting_and_path_is_an_option_with_the_field_default(self):
        argv = ["--centre-lat", "51.05", "--radius-km", "12", "--coordinate-decimals", "4", "--output-dir", "elsewhere"]
        settings, paths = parse_args(argv)
        self.assertEqual(settings, config.SampleConfig(centre_lat=51.05, radius_km=12.0, coordinate_decimals=4))
        self.assertEqual(paths, config.SamplePaths(output_dir=Path("elsewhere")))
        self.assertEqual(parse_args([]), (config.SampleConfig(), config.SamplePaths()))


if __name__ == "__main__":
    unittest.main()
