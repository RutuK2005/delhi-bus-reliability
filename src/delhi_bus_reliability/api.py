"""FastAPI app: JSON endpoints plus the single-page dashboard."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from . import analytics, config, live
from .eta import predict_eta

STATIC = Path(__file__).parent / "static"


class Store:
    """Loads the processed data once, on first use, so the server starts instantly."""

    @cached_property
    def events(self) -> pd.DataFrame:
        path = config.events_path()
        return pd.read_parquet(path) if path.exists() else pd.DataFrame()

    @cached_property
    def headways(self) -> pd.DataFrame:
        if self.events.empty:
            return pd.DataFrame()
        return analytics.flag_bunching(analytics.compute_headways(self.events))

    @cached_property
    def eta_bundle(self) -> dict | None:
        path = config.models_dir() / "eta_model.joblib"
        return joblib.load(path) if path.exists() else None

    def require_history(self) -> None:
        if self.events.empty:
            raise HTTPException(404, "No historical data yet. Run `busrel fetch-history`.")


def live_vehicles() -> dict:
    """Latest positions, each flagged bunched if its last stop arrival was bunched."""
    pos = live.latest_snapshot()
    if pos.empty:
        return {
            "available": False,
            "vehicles": [],
            "message": "No live data. Set OTD_API_KEY and run `busrel poll`.",
        }
    pos = pos.assign(status="unknown")
    ev_path = config.live_events_path()
    if ev_path.exists():
        hw = analytics.compute_headways(pd.read_parquet(ev_path))
        if not hw.empty:
            hw = analytics.flag_bunching(hw, min_samples=3)
            last = hw.sort_values("arrived_at").groupby("vehicle_id").tail(1)
            flag = last.set_index("vehicle_id")["bunched"].map({True: "bunched", False: "normal"})
            pos["status"] = pos["vehicle_id"].map(flag).fillna("unknown")
    cols = ["vehicle_id", "route_id", "trip_id", "lat", "lon", "timestamp", "status"]
    return {
        "available": True,
        "fetched_at": int(pos["fetched_at"].max()),
        "vehicles": pos[cols]
        .astype(object)
        .where(pos[cols].notna(), None)
        .to_dict(orient="records"),
    }


def create_app() -> FastAPI:
    """Build the app. Data paths come from :mod:`config` (env vars), read at request time."""
    app = FastAPI(title="Delhi Bus Reliability")
    store = Store()

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/summary")
    def summary() -> list[dict]:
        store.require_history()
        return analytics.route_summary(store.headways).to_dict(orient="records")

    @app.get("/api/bunching-by-hour")
    def bunching_by_hour() -> list[dict]:
        store.require_history()
        return analytics.by_hour(store.headways).to_dict(orient="records")

    @app.get("/api/headway-histogram")
    def headway_histogram(route: str = "534") -> dict:
        store.require_history()
        return analytics.headway_histogram(store.headways, route)

    @app.get("/api/days")
    def days(route: str = "534") -> list[int]:
        store.require_history()
        ev = store.events
        return sorted(int(d) for d in ev.loc[ev["route"] == route, "service_day"].unique())

    @app.get("/api/replay")
    def replay(route: str = "534", direction: str = "up", day: int | None = None) -> dict:
        store.require_history()
        if day is None:
            day = analytics.typical_day(store.headways, route, direction, 7, 11)
        data = analytics.string_diagram_data(store.events, store.headways, route, direction, day)
        if not data["trips"]:
            raise HTTPException(404, f"no trips for route {route} {direction} on day {day}")
        return data

    @app.get("/api/eta-metrics")
    def eta_metrics() -> dict:
        path = config.models_dir() / "eta_metrics.json"
        if not path.exists():
            raise HTTPException(404, "No model yet. Run `busrel train-eta`.")
        return json.loads(path.read_text())

    @app.get("/api/eta")
    def eta(route: str, direction: str, from_seq: int, to_seq: int, hour: int) -> dict:
        if store.eta_bundle is None:
            raise HTTPException(404, "No model yet. Run `busrel train-eta`.")
        if to_seq <= from_seq:
            raise HTTPException(422, "to_seq must be after from_seq")
        secs = predict_eta(store.eta_bundle, route, direction, from_seq, to_seq, hour)
        return {
            "route": route,
            "direction": direction,
            "from_seq": from_seq,
            "to_seq": to_seq,
            "hour": hour,
            "eta_min": round(secs / 60, 1),
        }

    @app.get("/api/live")
    def live_endpoint() -> dict:
        return live_vehicles()

    return app
