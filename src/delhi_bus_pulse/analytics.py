"""Headways, bunching and travel-time variability.

Headway = time between two consecutive buses of the same route and direction at the same
stop. A healthy route has headways close to the scheduled interval; bunching shows up as
a very short headway (two buses together) followed by a very long one (the gap behind them).
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from . import config

HEADWAY_SQL = """
SELECT service_day, route, direction, stop_seq, vehicle_id, trip_id, arrived_at,
       CAST(floor((arrived_at % 86400) / 3600) AS INTEGER) AS hour,
       arrived_at - LAG(arrived_at) OVER w AS headway_s,
       LAG(vehicle_id) OVER w AS prev_vehicle,
       LAG(trip_id) OVER w AS prev_trip
FROM events
WINDOW w AS (PARTITION BY service_day, route, direction, stop_seq ORDER BY arrived_at)
"""


def compute_headways(events: pd.DataFrame) -> pd.DataFrame:
    """One row per arrival that has a different bus arriving before it at the same stop."""
    con = duckdb.connect()
    con.register("events", events)
    hw = con.execute(HEADWAY_SQL).df()
    con.close()
    hw = hw[hw["headway_s"].notna() & (hw["prev_vehicle"] != hw["vehicle_id"])]
    return hw.astype({"headway_s": "int64"}).reset_index(drop=True)


def flag_bunching(
    hw: pd.DataFrame,
    bunch_ratio: float = config.BUNCH_RATIO,
    gap_ratio: float = config.GAP_RATIO,
    min_samples: int = 10,
) -> pd.DataFrame:
    """Add ``median_headway_s``, ``bunched`` and ``long_gap`` columns.

    The reference is the median headway at that stop in that hour of day, pooled across
    all service days. Stop-hours with fewer than ``min_samples`` headways fall back to the
    route/direction/hour median, which is less specific but not as noisy.
    """
    hw = hw.copy()
    fine = ["route", "direction", "stop_seq", "hour"]
    coarse = ["route", "direction", "hour"]
    g = hw.groupby(fine)["headway_s"]
    med_fine = g.transform("median").where(g.transform("size") >= min_samples)
    med_coarse = hw.groupby(coarse)["headway_s"].transform("median")
    hw["median_headway_s"] = med_fine.fillna(med_coarse)
    hw["bunched"] = hw["headway_s"] < bunch_ratio * hw["median_headway_s"]
    hw["long_gap"] = hw["headway_s"] > gap_ratio * hw["median_headway_s"]
    return hw


def _expected_wait_min(h: pd.Series) -> float:
    # A rider turning up at a random time lands in a long headway more often than a short
    # one, so the average wait is E[h^2] / (2 E[h]), not E[h] / 2.
    h = h.astype(float)
    return float((h**2).sum() / (2 * h.sum()) / 60)


def route_summary(hw: pd.DataFrame) -> pd.DataFrame:
    """Per route and direction: bunching rate, long-gap rate and what it costs riders."""
    rows = []
    for (route, direction), g in hw.groupby(["route", "direction"]):
        rows.append(
            {
                "route": route,
                "direction": direction,
                "headways": len(g),
                "median_headway_min": round(g["headway_s"].median() / 60, 1),
                "bunched_pct": round(100 * g["bunched"].mean(), 1),
                "long_gap_pct": round(100 * g["long_gap"].mean(), 1),
                "wait_if_even_min": round(g["headway_s"].mean() / 120, 1),
                "expected_wait_min": round(_expected_wait_min(g["headway_s"]), 1),
            }
        )
    return pd.DataFrame(rows)


def by_hour(hw: pd.DataFrame) -> pd.DataFrame:
    """Bunching and long-gap rates per route and hour of day."""
    out = (
        hw.groupby(["route", "hour"])
        .agg(
            headways=("headway_s", "size"),
            bunched=("bunched", "mean"),
            long_gap=("long_gap", "mean"),
            median_headway_s=("headway_s", "median"),
        )
        .reset_index()
    )
    out["bunched_pct"] = (100 * out.pop("bunched")).round(1)
    out["long_gap_pct"] = (100 * out.pop("long_gap")).round(1)
    out["median_headway_min"] = (out.pop("median_headway_s") / 60).round(1)
    return out


def worst_stop_hours(hw: pd.DataFrame, top: int = 10, min_headways: int = 50) -> pd.DataFrame:
    """Stop-hours with the highest bunching rate (ignoring thinly observed ones)."""
    out = (
        hw.groupby(["route", "direction", "stop_seq", "hour"])
        .agg(
            headways=("headway_s", "size"),
            bunched=("bunched", "mean"),
            median_headway_s=("headway_s", "median"),
        )
        .reset_index()
    )
    out = out[out["headways"] >= min_headways]
    out["bunched_pct"] = (100 * out.pop("bunched")).round(1)
    out["median_headway_min"] = (out.pop("median_headway_s") / 60).round(1)
    return out.sort_values("bunched_pct", ascending=False).head(top).reset_index(drop=True)


def segment_variability(events: pd.DataFrame, top: int = 10, min_trips: int = 100) -> pd.DataFrame:
    """Travel time between consecutive stops and how unpredictable it is.

    ``buffer_index`` = (p95 - median) / median: the extra time, as a share of the typical
    time, a rider must budget to be on time 19 days out of 20.
    """
    ev = events.sort_values(["trip_id", "stop_seq"])
    g = ev.groupby("trip_id")
    seg = ev.assign(
        to_seq=g["stop_seq"].shift(-1), travel_s=g["arrived_at"].shift(-1) - ev["arrived_at"]
    )
    seg = seg[seg["to_seq"] == seg["stop_seq"] + 1]
    out = (
        seg.groupby(["route", "direction", "stop_seq"])["travel_s"]
        .agg(
            trips="size",
            median_s="median",
            p90_s=lambda s: s.quantile(0.9),
            p95_s=lambda s: s.quantile(0.95),
        )
        .reset_index()
    )
    out = out[out["trips"] >= min_trips]
    out["buffer_index"] = ((out["p95_s"] - out["median_s"]) / out["median_s"]).round(2)
    out = out.rename(columns={"stop_seq": "from_seq"})
    out.insert(3, "to_seq", out["from_seq"] + 1)
    return out.sort_values("buffer_index", ascending=False).head(top).reset_index(drop=True)


def headway_histogram(hw: pd.DataFrame, route: str, bin_min: int = 2, max_min: int = 60) -> dict:
    """Headway distribution for one route, in minutes, for the dashboard."""
    h = hw.loc[hw["route"] == route, "headway_s"] / 60
    edges = np.arange(0, max_min + bin_min, bin_min)
    counts, _ = np.histogram(h.clip(upper=max_min - 1e-9), bins=edges)
    return {"edges": edges.tolist(), "counts": counts.tolist()}


def typical_day(hw: pd.DataFrame, route: str, direction: str, start_h: int, end_h: int) -> int:
    """The service day whose bunching rate in the window is the median one, so plots show
    an ordinary day rather than the worst."""
    w = hw[
        (hw["route"] == route)
        & (hw["direction"] == direction)
        & hw["hour"].between(start_h, end_h - 1)
    ]
    rates = w.groupby("service_day")["bunched"].mean().sort_values()
    return int(rates.index[len(rates) // 2])


def string_diagram_data(
    events: pd.DataFrame, hw: pd.DataFrame, route: str, direction: str, service_day: int
) -> dict:
    """Time-vs-stop lines for every trip on one route/direction/day, plus bunched arrivals.

    In this "string diagram" each bus is a line climbing through the stops. Evenly spaced
    parallel lines = good service; lines that converge and run together = bunching.
    """
    sel = (
        (events["route"] == route)
        & (events["direction"] == direction)
        & (events["service_day"] == service_day)
    )
    ev = events[sel].sort_values(["trip_id", "stop_seq"])
    trips = [
        {
            "trip_id": tid,
            "vehicle_id": g["vehicle_id"].iloc[0],
            "points": g[["arrived_at", "stop_seq"]].to_numpy().tolist(),
        }
        for tid, g in ev.groupby("trip_id", sort=False)
    ]
    sel_hw = (
        (hw["route"] == route)
        & (hw["direction"] == direction)
        & (hw["service_day"] == service_day)
        & hw["bunched"]
    )
    bunched = hw.loc[sel_hw, ["arrived_at", "stop_seq", "trip_id", "prev_trip", "headway_s"]]
    return {
        "route": route,
        "direction": direction,
        "service_day": int(service_day),
        "trips": trips,
        "bunched": bunched.to_dict(orient="records"),
        "max_seq": int(ev["stop_seq"].max()) if len(ev) else 0,
    }
