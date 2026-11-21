"""Historical loader for the IIIT-Delhi bus dataset (routes 425 and 534, three months).

The zip is laid out as ``Month_{m}/{route}/Day{d}.xlsx``. Each sheet lists stop-arrival
events (Node = stop sequence, Number = vehicle, Route = up/down, Time = HH:MM:SS:mmm).
There are no calendar dates, so Day d of Month m becomes the synthetic service day
``m*100 + d``.
"""

from __future__ import annotations

import io
import logging
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

from . import config
from .events import clean_events, normalise_vehicle_id

log = logging.getLogger(__name__)

FILE_RE = re.compile(r"Month_(\d+)/(\d+)/Day(\d+)\.xlsx$")


def download_history(dest: Path, url: str = config.HISTORY_URL, force: bool = False) -> Path:
    """Download the dataset zip to ``dest`` unless it is already cached."""
    if dest.exists() and not force:
        log.info("using cached %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    tmp.replace(dest)
    return dest


def parse_time(s: pd.Series) -> pd.Series:
    """'05:17:17:000' -> 19037 (seconds after midnight, milliseconds rounded)."""
    parts = s.astype(str).str.split(":", expand=True).astype(float)
    secs = parts[0] * 3600 + parts[1] * 60 + parts[2] + parts[3] / 1000
    return secs.round().astype("int64")


def read_zip(zip_path: Path) -> pd.DataFrame:
    """Read every day sheet in the zip into one raw frame, keeping the sheet row order."""
    frames = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            m = FILE_RE.search(name)
            if not m:
                continue
            month, route, day = int(m[1]), m[2], int(m[3])
            sheet = pd.read_excel(io.BytesIO(zf.read(name)), engine="openpyxl")
            frames.append(
                pd.DataFrame(
                    {
                        "service_day": month * 100 + day,
                        "route": route,
                        "direction": sheet["Route"].astype(str).str.strip().str.lower(),
                        "vehicle_id": normalise_vehicle_id(sheet["Number"]),
                        "stop_seq": sheet["Node"].astype("int64"),
                        "arrived_at": parse_time(sheet["Time"]),
                        "row": range(len(sheet)),
                    }
                )
            )
    if not frames:
        raise ValueError(f"no Month_*/<route>/Day*.xlsx files found in {zip_path}")
    return pd.concat(frames, ignore_index=True)


def assign_trips(raw: pd.DataFrame, max_gap_s: int = config.MAX_GAP_WITHIN_TRIP_S) -> pd.DataFrame:
    """Split each vehicle's day into trips.

    The sheets list a vehicle's events trip by trip, so walking them in sheet order a new
    trip starts when the direction flips, the stop sequence stops increasing, or the bus
    goes silent (or jumps back in time) for more than ``max_gap_s``.
    """
    df = raw.sort_values(["service_day", "route", "vehicle_id", "row"], kind="stable")
    keys = ["service_day", "route", "vehicle_id"]
    g = df.groupby(keys)
    gap = g["arrived_at"].diff()
    gap = gap.where(gap > -12 * 3600, gap + 86400)  # 23:58 -> 00:03 is a 5 min gap
    new_trip = (
        g.cumcount().eq(0)
        | df["direction"].ne(g["direction"].shift())
        | g["stop_seq"].diff().le(0)
        | gap.abs().gt(max_gap_s)
    )
    trip_no = new_trip.astype(int).groupby([df[k] for k in keys]).cumsum()
    df["trip_id"] = (
        df["service_day"].astype(str)
        + "-"
        + df["route"]
        + "-"
        + df["vehicle_id"]
        + "-"
        + trip_no.astype(str)
    )
    df["stop_id"] = ""
    return df.drop(columns="row")


def load_history(zip_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Zip -> cleaned canonical event table plus cleaning stats."""
    raw = read_zip(zip_path)
    # Exact repeats must go before trip assignment, or a repeated stop looks like a new trip.
    deduped = raw.drop_duplicates(subset=[c for c in raw.columns if c != "row"])
    events, stats = clean_events(assign_trips(deduped))
    stats["duplicates"] += len(raw) - len(deduped)
    stats["input"] = len(raw)
    return events, stats


def save_events(df: pd.DataFrame, path: Path) -> Path:
    """Write the event table to Parquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_events(path: Path | None = None) -> pd.DataFrame:
    """Read the processed event table, with a helpful error if it isn't built yet."""
    path = path or config.events_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `busrel fetch-history` first.")
    return pd.read_parquet(path)
