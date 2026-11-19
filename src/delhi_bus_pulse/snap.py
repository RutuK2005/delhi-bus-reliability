"""Turn raw vehicle positions into stop-arrival events.

Each position is compared only with the stops of its own trip (from static GTFS). If the
nearest one is within the radius, the bus is "at" that stop; the first such position per
stop is the arrival. Positions between stops are simply not events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .events import clean_events

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in metres. Works on scalars or arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def positions_to_events(
    positions: pd.DataFrame,
    stops: pd.DataFrame,
    radius_m: float = config.SNAP_RADIUS_M,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Snap positions to stops and return canonical events plus counts for each step.

    ``stops`` is the output of :func:`gtfs_static.trip_stops`.
    """
    stats = {"positions": len(positions)}
    pos = positions.dropna(subset=["trip_id"]).reset_index(drop=True)
    pos["pos_id"] = np.arange(len(pos))
    pairs = pos.merge(stops, on="trip_id")
    stats["matched_trip"] = int(pairs["pos_id"].nunique())

    pairs["dist_m"] = haversine_m(pairs["lat"], pairs["lon"], pairs["stop_lat"], pairs["stop_lon"])
    nearest = pairs.loc[pairs.groupby("pos_id")["dist_m"].idxmin()]
    at_stop = nearest[nearest["dist_m"] <= radius_m].copy()
    stats["within_radius"] = len(at_stop)

    local = pd.to_datetime(at_stop["timestamp"], unit="s", utc=True).dt.tz_convert(config.TIMEZONE)
    at_stop["local"] = local.dt.tz_localize(None)
    # A trip belongs to the service day it started on, even if it runs past midnight.
    start = at_stop.groupby(["trip_id", "vehicle_id"])["local"].transform("min").dt.normalize()
    at_stop["service_day"] = start.dt.strftime("%Y%m%d").astype(int)
    at_stop["arrived_at"] = (at_stop["local"] - start).dt.total_seconds().astype(int)

    first = at_stop.sort_values("arrived_at").drop_duplicates(
        ["service_day", "trip_id", "vehicle_id", "stop_seq"]
    )
    events = pd.DataFrame(
        {
            "service_day": first["service_day"],
            "route": first["route"],
            "direction": first["direction"].astype(str),
            "vehicle_id": first["vehicle_id"],
            "trip_id": (
                first["service_day"].astype(str)
                + "-"
                + first["trip_id"]
                + "-"
                + first["vehicle_id"]
            ),
            "stop_seq": first["stop_seq"],
            "stop_id": first["stop_id"],
            "arrived_at": first["arrived_at"],
        }
    )
    # Trips still in progress are short, so keep anything with two or more stops.
    events, clean_stats = clean_events(events, min_events_per_trip=2)
    stats["events"] = clean_stats["output"]
    return events, stats
