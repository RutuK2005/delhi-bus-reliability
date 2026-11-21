import shutil

import pandas as pd
import pytest
from conftest import BASE_TS, STOP_STEP, stop_latlon

from delhi_bus_reliability.gtfs_static import read_gtfs, trip_stops
from delhi_bus_reliability.snap import haversine_m, positions_to_events


def test_haversine():
    assert haversine_m(28.0, 77.0, 29.0, 77.0) == pytest.approx(111_195, rel=1e-3)
    assert haversine_m(28.6, 77.2, 28.6, 77.2) == 0


def test_trip_stops_renumbers_sequence(gtfs_dir):
    stops = trip_stops(read_gtfs(gtfs_dir))
    assert stops["stop_seq"].tolist() == [1, 2, 3, 4, 5]
    assert set(stops["route"]) == {"534"}


def test_read_gtfs_from_zip(gtfs_dir, tmp_path):
    zip_path = shutil.make_archive(str(tmp_path / "gtfs"), "zip", gtfs_dir)
    assert len(read_gtfs(zip_path)["stops"]) == 5


def test_positions_to_events(gtfs_dir):
    rows = []
    for i in range(1, 6):
        lat, lon = stop_latlon(i)
        t = BASE_TS + 120 * (i - 1)
        rows.append(("V1", "T1", lat + 0.0002, lon, t))  # ~22 m from the stop
        rows.append(("V1", "T1", lat, lon, t + 20))  # still dwelling: not a new arrival
        rows.append(("V1", "T1", lat + STOP_STEP / 2, lon, t + 60))  # between stops
    rows.append(("V9", "UNKNOWN", 28.63, 77.22, BASE_TS))
    positions = pd.DataFrame(rows, columns=["vehicle_id", "trip_id", "lat", "lon", "timestamp"])

    events, stats = positions_to_events(positions, trip_stops(read_gtfs(gtfs_dir)), radius_m=60)

    assert stats["positions"] == 16
    assert stats["matched_trip"] == 15
    assert stats["within_radius"] == 10
    assert events["stop_seq"].tolist() == [1, 2, 3, 4, 5]
    assert events["stop_id"].tolist() == ["S1", "S2", "S3", "S4", "S5"]
    assert (events["service_day"] == 20261119).all()
    assert events["arrived_at"].tolist() == [8 * 3600 + 120 * k for k in range(5)]
    assert events["route"].iloc[0] == "534"


def test_radius_excludes_far_positions(gtfs_dir):
    lat, lon = stop_latlon(1)
    positions = pd.DataFrame(
        [("V1", "T1", lat + 0.001, lon, BASE_TS)],  # ~110 m away
        columns=["vehicle_id", "trip_id", "lat", "lon", "timestamp"],
    )
    events, stats = positions_to_events(positions, trip_stops(read_gtfs(gtfs_dir)), radius_m=60)
    assert events.empty and stats["within_radius"] == 0
