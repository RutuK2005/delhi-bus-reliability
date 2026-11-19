"""Live GTFS-Realtime poller for Delhi Open Transit Data.

Fetches the VehiclePositions protobuf, flattens it into rows and appends each poll to
date-partitioned Parquet (``positions/date=YYYY-MM-DD/HHMMSS.parquet``). Only vehicle data
is kept: id, trip, position, timestamp. Nothing about passengers exists in the feed or here.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
import requests
from google.transit import gtfs_realtime_pb2

from . import config

log = logging.getLogger(__name__)
IST = ZoneInfo(config.TIMEZONE)
POSITION_COLUMNS = [
    "fetched_at",
    "timestamp",
    "vehicle_id",
    "trip_id",
    "route_id",
    "lat",
    "lon",
    "speed",
]
RETRY_STATUS = {429, 500, 502, 503, 504}


class FeedError(RuntimeError):
    """The feed could not be fetched. Messages never include the API key."""


def get_api_key() -> str:
    """Read the OTD key from the environment or explain how to get one."""
    key = os.environ.get(config.OTD_KEY_ENV, "").strip()
    if not key:
        raise FeedError(
            f"No API key. Register at https://otd.delhi.gov.in for a free key and set "
            f"{config.OTD_KEY_ENV}=<key>. Historical commands work without it."
        )
    return key


def fetch_feed(
    key: str,
    url: str = config.OTD_VEHICLE_POSITIONS_URL,
    session: requests.Session | None = None,
    timeout: float = 15,
    retries: int = 3,
    backoff_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """GET the protobuf, retrying network errors and 429/5xx with exponential backoff."""
    session = session or requests.Session()
    last = "no attempt made"
    for attempt in range(retries + 1):
        if attempt:
            sleep(backoff_s * 2 ** (attempt - 1))
        try:
            resp = session.get(url, params={"key": key}, timeout=timeout)
        except requests.RequestException as exc:
            # str(exc) can contain the full URL with the key in it, so log only the type.
            last = type(exc).__name__
            continue
        if resp.status_code in (401, 403):
            raise FeedError(f"API key rejected (HTTP {resp.status_code}).")
        if resp.status_code in RETRY_STATUS:
            last = f"HTTP {resp.status_code}"
            continue
        if resp.status_code != 200:
            raise FeedError(f"unexpected HTTP {resp.status_code}")
        return resp.content
    raise FeedError(f"feed fetch failed after {retries + 1} attempts ({last})")


def parse_vehicle_positions(content: bytes, fetched_at: float | None = None) -> pd.DataFrame:
    """Flatten a VehiclePositions FeedMessage into one row per vehicle."""
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.ParseFromString(content)
    fetched_at = fetched_at if fetched_at is not None else time.time()
    rows = []
    for entity in feed.entity:
        if not entity.HasField("vehicle"):
            continue
        v = entity.vehicle
        if not v.HasField("position"):
            continue
        rows.append(
            {
                "fetched_at": int(fetched_at),
                "timestamp": int(v.timestamp or feed.header.timestamp or fetched_at),
                "vehicle_id": v.vehicle.id or v.vehicle.label or entity.id,
                "trip_id": v.trip.trip_id or None,
                "route_id": v.trip.route_id or None,
                "lat": v.position.latitude,
                "lon": v.position.longitude,
                "speed": v.position.speed if v.position.HasField("speed") else None,
            }
        )
    return pd.DataFrame(rows, columns=POSITION_COLUMNS)


def save_snapshot(df: pd.DataFrame, root: Path, fetched_at: float) -> Path:
    """Write one poll to ``root/date=YYYY-MM-DD/HHMMSS.parquet`` (IST)."""
    ts = datetime.fromtimestamp(fetched_at, IST)
    path = root / f"date={ts:%Y-%m-%d}" / f"{ts:%H%M%S}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def poll(
    key: str,
    interval_s: int = 30,
    max_polls: int | None = None,
    root: Path | None = None,
    fetch: Callable[[str], bytes] = fetch_feed,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Poll until stopped (or ``max_polls``). Returns the number of snapshots written."""
    interval_s = max(interval_s, config.MIN_POLL_INTERVAL_S)
    root = root or config.live_positions_dir()
    written = n = 0
    while max_polls is None or n < max_polls:
        n += 1
        started = time.time()
        try:
            df = parse_vehicle_positions(fetch(key), fetched_at=started)
            path = save_snapshot(df, root, started)
            written += 1
            log.info("poll %d: %d vehicles -> %s", n, len(df), path)
        except FeedError as exc:
            if "rejected" in str(exc):
                raise
            log.warning("poll %d failed: %s", n, exc)
        if max_polls is None or n < max_polls:
            sleep(max(0.0, interval_s - (time.time() - started)))
    return written


def read_positions(root: Path | None = None) -> pd.DataFrame:
    """All stored positions, one row per (vehicle, timestamp), via DuckDB over the
    partitioned Parquet files."""
    root = root or config.live_positions_dir()
    files = list(root.glob("date=*/*.parquet"))
    if not files:
        return pd.DataFrame(columns=POSITION_COLUMNS)
    pattern = (root / "date=*" / "*.parquet").as_posix()
    # The same position is repeated across polls when a bus hasn't reported again.
    sql = f"""
        SELECT * EXCLUDE (date) FROM read_parquet('{pattern}', hive_partitioning = true)
        QUALIFY row_number() OVER (PARTITION BY vehicle_id, timestamp ORDER BY fetched_at) = 1
        ORDER BY vehicle_id, timestamp
    """
    return duckdb.sql(sql).df()


def latest_snapshot(root: Path | None = None) -> pd.DataFrame:
    """The most recent poll, or an empty frame if nothing has been polled yet."""
    root = root or config.live_positions_dir()
    files = sorted(root.glob("date=*/*.parquet"))
    return pd.read_parquet(files[-1]) if files else pd.DataFrame(columns=POSITION_COLUMNS)
