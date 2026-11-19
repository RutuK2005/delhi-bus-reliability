"""Static GTFS reader (Delhi OTD publishes it at https://otd.delhi.gov.in/data/static/).

Only the files needed to snap vehicles to stops are read: stops, routes, trips and
stop_times. Accepts either the downloaded zip or an extracted folder.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

NEEDED = ("stops", "routes", "trips", "stop_times")


def read_gtfs(path: Path) -> dict[str, pd.DataFrame]:
    """Read the needed GTFS tables. All id columns stay strings."""
    path = Path(path)
    tables: dict[str, pd.DataFrame] = {}
    if path.is_dir():
        for name in NEEDED:
            tables[name] = pd.read_csv(path / f"{name}.txt", dtype=str)
    else:
        with zipfile.ZipFile(path) as zf:
            # Some feeds nest the files inside a folder in the zip.
            by_name = {Path(n).name: n for n in zf.namelist()}
            for name in NEEDED:
                member = by_name.get(f"{name}.txt")
                if member is None:
                    raise FileNotFoundError(f"{name}.txt missing from {path}")
                tables[name] = pd.read_csv(io.BytesIO(zf.read(member)), dtype=str)
    return tables


def trip_stops(gtfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (trip, stop) with coordinates and a clean 1..n stop sequence.

    Columns: trip_id, route, direction, stop_seq, stop_id, stop_lat, stop_lon.
    """
    routes = gtfs["routes"].copy()
    name = routes.get("route_short_name", pd.Series(index=routes.index, dtype=str))
    routes["route"] = name.fillna(routes.get("route_long_name")).fillna(routes["route_id"])

    trips = gtfs["trips"].copy()
    if "direction_id" not in trips:
        trips["direction_id"] = "0"
    trips["direction"] = trips["direction_id"].fillna("0")
    trips = trips.merge(routes[["route_id", "route"]], on="route_id", how="left")

    st = gtfs["stop_times"][["trip_id", "stop_id", "stop_sequence"]].copy()
    st["stop_sequence"] = st["stop_sequence"].astype(int)
    # GTFS only promises stop_sequence increases, not that it starts at 1 or has no gaps.
    st["stop_seq"] = st.groupby("trip_id")["stop_sequence"].rank(method="first").astype(int)

    stops = gtfs["stops"][["stop_id", "stop_lat", "stop_lon"]].astype(
        {"stop_lat": float, "stop_lon": float}
    )
    out = st.merge(stops, on="stop_id").merge(
        trips[["trip_id", "route", "direction"]], on="trip_id"
    )
    cols = ["trip_id", "route", "direction", "stop_seq", "stop_id", "stop_lat", "stop_lon"]
    return out[cols].sort_values(["trip_id", "stop_seq"]).reset_index(drop=True)
