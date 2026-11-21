"""Small synthetic fixtures. Nothing here touches the network or the real dataset."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from google.transit import gtfs_realtime_pb2

from delhi_bus_reliability.events import COLUMNS


def make_events(
    days: tuple[int, ...] = (101, 102, 103, 201, 202),
    n_trips: int = 12,
    n_stops: int = 12,
    headway_s: int = 600,
    seg_s: int = 60,
    seed: int = 0,
) -> pd.DataFrame:
    """Buses every 10 min on route 9 up, except bus 5 which runs 1 min behind bus 4."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in days:
        for k in range(n_trips):
            t = 6 * 3600 + k * headway_s
            if k == 5:
                t = 6 * 3600 + 4 * headway_s + 60
            veh = f"DL1PC{k:04d}"
            for s in range(1, n_stops + 1):
                rows.append((day, "9", "up", veh, f"{day}-9-{veh}-1", s, "", int(t)))
                t += seg_s + int(rng.integers(0, 30))
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture
def events() -> pd.DataFrame:
    return make_events()


# Five stops ~500 m apart going north from Connaught Place-ish.
STOP_LAT0, STOP_LON = 28.6300, 77.2200
STOP_STEP = 0.0045


def stop_latlon(i: int) -> tuple[float, float]:
    """Coordinates of stop i (1-based)."""
    return STOP_LAT0 + (i - 1) * STOP_STEP, STOP_LON


@pytest.fixture
def gtfs_dir(tmp_path: Path) -> Path:
    d = tmp_path / "gtfs"
    d.mkdir()
    stops = pd.DataFrame(
        {
            "stop_id": [f"S{i}" for i in range(1, 6)],
            "stop_name": [f"Stop {i}" for i in range(1, 6)],
            "stop_lat": [stop_latlon(i)[0] for i in range(1, 6)],
            "stop_lon": [stop_latlon(i)[1] for i in range(1, 6)],
        }
    )
    stops.to_csv(d / "stops.txt", index=False)
    pd.DataFrame({"route_id": ["R1"], "route_short_name": ["534"], "route_type": [3]}).to_csv(
        d / "routes.txt", index=False
    )
    pd.DataFrame(
        {"route_id": ["R1"], "service_id": ["WK"], "trip_id": ["T1"], "direction_id": ["0"]}
    ).to_csv(d / "trips.txt", index=False)
    pd.DataFrame(
        {
            "trip_id": ["T1"] * 5,
            "arrival_time": [f"08:0{i}:00" for i in range(5)],
            "departure_time": [f"08:0{i}:00" for i in range(5)],
            "stop_id": [f"S{i}" for i in range(1, 6)],
            "stop_sequence": [10, 20, 30, 40, 50],  # gaps on purpose
        }
    ).to_csv(d / "stop_times.txt", index=False)
    return d


BASE_TS = int(datetime(2026, 11, 19, 8, 0, tzinfo=ZoneInfo("Asia/Kolkata")).timestamp())


def make_feed(vehicles: list[dict], header_ts: int = BASE_TS) -> bytes:
    """Serialise a VehiclePositions FeedMessage with the official bindings."""
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.header.gtfs_realtime_version = "2.0"
    feed.header.timestamp = header_ts
    for i, v in enumerate(vehicles):
        e = feed.entity.add()
        e.id = str(i)
        e.vehicle.vehicle.id = v["vehicle_id"]
        if v.get("trip_id"):
            e.vehicle.trip.trip_id = v["trip_id"]
            e.vehicle.trip.route_id = v.get("route_id", "R1")
        e.vehicle.position.latitude = v["lat"]
        e.vehicle.position.longitude = v["lon"]
        e.vehicle.timestamp = v["timestamp"]
    return feed.SerializeToString()
