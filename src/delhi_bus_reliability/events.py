"""The canonical stop-arrival event table that both data sources produce.

One row = one bus observed arriving at one stop:

    service_day  int   YYYYMMDD for live data, month*100+day for the historical set
    route        str   route name, e.g. "534"
    direction    str   "up"/"down" (historical) or GTFS direction_id
    vehicle_id   str   registration number, spaces removed
    trip_id      str   one run of a vehicle from one end of the route to the other
    stop_seq     int   position of the stop along the route (1 = first stop)
    stop_id      str   GTFS stop_id when known, else empty
    arrived_at   int   seconds after midnight of the service day (can exceed 86400)
"""

from __future__ import annotations

import pandas as pd

from . import config

COLUMNS = [
    "service_day",
    "route",
    "direction",
    "vehicle_id",
    "trip_id",
    "stop_seq",
    "stop_id",
    "arrived_at",
]


def normalise_vehicle_id(s: pd.Series) -> pd.Series:
    """'DL1PC 5373' and 'dl1pc5373' are the same bus."""
    return s.astype(str).str.replace(r"\s+", "", regex=True).str.upper()


def fix_day_wrap(df: pd.DataFrame) -> pd.DataFrame:
    """Add 24h to events after a trip crosses midnight (time jumps back by more than 12h)."""
    df = df.sort_values(["trip_id", "stop_seq"], kind="stable")
    jump = df.groupby("trip_id")["arrived_at"].diff() < -12 * 3600
    df["arrived_at"] = df["arrived_at"] + jump.astype(int).groupby(df["trip_id"]).cumsum() * 86400
    return df


def clean_events(
    df: pd.DataFrame, min_events_per_trip: int = config.MIN_EVENTS_PER_TRIP
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Dedupe, drop impossible and out-of-order events, drop stub trips.

    Expects ``trip_id`` to be assigned already. Returns the cleaned frame plus a
    dict of how many rows each rule removed, so the loader can report it.
    """
    stats: dict[str, int] = {"input": len(df)}
    df = df.copy()
    df["vehicle_id"] = normalise_vehicle_id(df["vehicle_id"])

    before = len(df)
    df = df.drop_duplicates(["trip_id", "stop_seq"], keep="first")
    stats["duplicates"] = before - len(df)

    before = len(df)
    df = df[(df["arrived_at"] >= 0) & (df["arrived_at"] < 48 * 3600) & (df["stop_seq"] >= 1)]
    stats["impossible_time_or_seq"] = before - len(df)

    df = fix_day_wrap(df)

    # Within a trip, stop_seq increases, so arrival time must too. Keep an event only
    # if it is later than everything before it in the trip.
    before = len(df)
    running_max = df.groupby("trip_id")["arrived_at"].cummax()
    prev_max = running_max.groupby(df["trip_id"]).shift()
    df = df[prev_max.isna() | (df["arrived_at"] > prev_max)]
    stats["out_of_order"] = before - len(df)

    before = len(df)
    size = df.groupby("trip_id")["stop_seq"].transform("size")
    df = df[size >= min_events_per_trip]
    stats["short_trips"] = before - len(df)

    df = df[COLUMNS].sort_values(["service_day", "route", "direction", "trip_id", "stop_seq"])
    df = df.astype({"service_day": "int64", "stop_seq": "int64", "arrived_at": "int64"})
    stats["output"] = len(df)
    return df.reset_index(drop=True), stats
