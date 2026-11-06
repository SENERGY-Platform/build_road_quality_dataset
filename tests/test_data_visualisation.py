# Copyright (c) 2026 InfAI (CC SES)
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_visualisation import config
from src.data_visualisation.__main__ import parse_args
from src.data_visualisation.area import on_car_roads, within_radius
from src.data_visualisation.geo import distance_m
from src.data_visualisation.pipeline import build_visualisation_sample, write_sample
from src.data_visualisation.privacy import anonymise

LAT0, LON0 = config.LEIPZIG_MARKET_SQUARE
STEP_LAT = 100 / 111_195   # about 100 m northwards


def _readings(device: str, start: str, n: int, lat0: float = LAT0, lon0: float = LON0) -> pd.DataFrame:
    """``n`` readings one second apart, driving north in 100 m steps."""
    return pd.DataFrame({
        "device": device, "timestamp": pd.date_range(start, periods=n, freq="1s"),
        "latitude": lat0 + STEP_LAT * np.arange(n), "longitude": lon0,
        "vibration_x": 1.0, "vibration_y": 2.0, "vibration_z": 10.0, "speed": 30.0,
    })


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

    def test_config_rejects_a_road_distance_beyond_the_osm_limit(self):
        with self.assertRaises(ValueError):
            config.SampleConfig(max_road_distance_m=10)


class PublishTest(unittest.TestCase):
    def test_anonymise_keeps_only_date_and_rounded_position_in_sorted_order(self):
        df = _readings("a", "2025-07-01 23:59:58", 2).iloc[::-1]
        df = df.assign(latitude=df["latitude"] + 0.0000049)
        out = anonymise(df, decimals=5)
        self.assertEqual(out.columns.tolist(), config.OUTPUT_COLUMNS)
        self.assertEqual(out["date"].tolist(), ["2025-07-01", "2025-07-01"])
        self.assertEqual(out["latitude"].tolist(), sorted(np.round(df["latitude"], 5)))


class PipelineTest(unittest.TestCase):
    def setUp(self):
        """Inputs for one 3 km car trip."""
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

    def test_sample_holds_moving_car_readings_and_writes_all_files(self):
        settings = config.SampleConfig()
        paths = config.SamplePaths(raw_dir=self.tmp / "raw", road_locations=self.tmp / "roads.parquet",
                                   output_dir=self.tmp / "out")
        sample, counts = build_visualisation_sample(settings, paths)
        csv_path, summary_path = write_sample(sample, counts, settings, paths)
        self.assertEqual(counts["car_readings"], 31)
        self.assertEqual(len(sample), 30)   # all but the slow one
        self.assertEqual(csv_path.name, "road_quality_points.csv")
        self.assertEqual(pd.read_csv(csv_path).columns.tolist(), config.OUTPUT_COLUMNS)
        summary = json.loads(summary_path.read_text())
        self.assertEqual(summary["rows_after_step"], counts)


class CliTest(unittest.TestCase):
    def test_every_setting_and_path_is_an_option_with_the_field_default(self):
        argv = ["--centre-lat", "51.05", "--radius-km", "12", "--coordinate-decimals", "4", "--output-dir", "elsewhere"]
        settings, paths = parse_args(argv)
        self.assertEqual(settings, config.SampleConfig(centre_lat=51.05, radius_km=12.0, coordinate_decimals=4))
        self.assertEqual(paths, config.SamplePaths(output_dir=Path("elsewhere")))
        self.assertEqual(parse_args([]), (config.SampleConfig(), config.SamplePaths()))


if __name__ == "__main__":
    unittest.main()
