"""Paths and tunable constants in one place."""

from __future__ import annotations

import os
from pathlib import Path

HISTORY_URL = "https://github.com/bus-data/bus-data.github.io/raw/master/asset/dataset.zip"
OTD_VEHICLE_POSITIONS_URL = "https://otd.delhi.gov.in/api/realtime/VehiclePositions.pb"
OTD_KEY_ENV = "OTD_API_KEY"

# A headway shorter than BUNCH_RATIO x (median headway for that stop and hour) counts as
# bunched; longer than GAP_RATIO x median counts as a long gap. 0.25 means "the next bus
# turned up in under a quarter of the usual interval", which riders experience as two
# buses arriving together.
BUNCH_RATIO = 0.25
GAP_RATIO = 2.0

# Positions within this distance of a stop count as "at the stop".
SNAP_RADIUS_M = 60.0

# The portal asks clients not to hammer the API.
MIN_POLL_INTERVAL_S = 20

# A bus that goes quiet for longer than this has ended its trip (or the tracker dropped).
MAX_GAP_WITHIN_TRIP_S = 30 * 60
MIN_EVENTS_PER_TRIP = 5

TIMEZONE = "Asia/Kolkata"


def data_dir() -> Path:
    """Root data folder (gitignored). Override with BUSREL_DATA_DIR."""
    return Path(os.environ.get("BUSREL_DATA_DIR", "data"))


def models_dir() -> Path:
    """Folder for trained models and their metrics. Override with BUSREL_MODELS_DIR."""
    return Path(os.environ.get("BUSREL_MODELS_DIR", "models"))


def events_path() -> Path:
    return data_dir() / "processed" / "events.parquet"


def live_positions_dir() -> Path:
    return data_dir() / "live" / "positions"


def live_events_path() -> Path:
    return data_dir() / "live" / "events.parquet"
