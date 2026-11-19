"""ETA prediction: how long will this bus take from its current stop to a stop further on?

Training rows are (origin stop, destination stop) pairs cut out of real trips. Each row
gets static features (route, stops, hour, weekday proxy), a historical-median estimate,
and one real-time feature: how long the most recent bus to finish the same stretch took.
That last one is the "recent conditions" signal a live system would have.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

# Destination = the event k positions further along the same trip.
OFFSETS = (1, 2, 3, 4, 5, 7, 10, 13, 16, 20, 25, 30, 40)
HORIZONS = (("1-5", 1, 5), ("6-15", 6, 15), ("16+", 16, 10_000))
FEATURES = [
    "route_code",
    "dir_code",
    "from_seq",
    "to_seq",
    "n_segments",
    "hour",
    "weekday_proxy",
    "hist_median_s",
    "ahead_travel_s",
    "ahead_age_s",
]
KEYS = ["route", "direction", "service_day"]


def weekday_proxy(service_day: pd.Series) -> pd.Series:
    """Day-of-week stand-in.

    Live service days are real dates (YYYYMMDD), so they get the real weekday. The
    historical set only has Month/Day indices; assuming the days are consecutive, the day
    number since the start of the data mod 7 lines up with the (unknown) weekday.
    """
    if service_day.min() > 19_000_000:
        return pd.to_datetime(service_day.astype(str), format="%Y%m%d").dt.weekday
    order = {d: i for i, d in enumerate(sorted(service_day.unique()))}
    return service_day.map(order) % 7


def dense_arrivals(events: pd.DataFrame) -> pd.DataFrame:
    """Per trip, an arrival time at every stop between its first and last stop, with
    skipped stops linearly interpolated."""
    ev = events.sort_values(["trip_id", "stop_seq"])
    span = ev.groupby("trip_id", sort=False)["stop_seq"].agg(["min", "max"])
    grid = pd.DataFrame(
        {
            "trip_id": np.repeat(span.index.to_numpy(), span["max"] - span["min"] + 1),
            "stop_seq": np.concatenate(
                [np.arange(a, b + 1) for a, b in zip(span["min"], span["max"], strict=True)]
            ),
        }
    )
    d = grid.merge(ev[["trip_id", "stop_seq", "arrived_at"]], how="left")
    # Every trip starts and ends with a real observation, so a plain interpolation over
    # the stacked column never mixes two trips.
    d["arrived_at"] = d["arrived_at"].astype(float).interpolate()
    attrs = ev.drop_duplicates("trip_id")[["trip_id", *KEYS]]
    return d.merge(attrs, on="trip_id", how="left")


def segment_cumulative(dense: pd.DataFrame) -> pd.DataFrame:
    """Median time of each stop-to-next-stop segment by hour, as a running total.

    ``cum_s`` at stop n = sum of the median segment times before stop n, so the historical
    estimate for any stretch is cum_s(to) - cum_s(from).
    """
    d = dense.sort_values(["trip_id", "stop_seq"])
    d = d.assign(
        seg_s=d.groupby("trip_id")["arrived_at"].shift(-1) - d["arrived_at"],
        hour=(d["arrived_at"] % 86400 // 3600).astype(int),
    ).dropna(subset=["seg_s"])
    fine = d.groupby(["route", "direction", "stop_seq", "hour"])["seg_s"].median()
    coarse = d.groupby(["route", "direction", "stop_seq"])["seg_s"].median()
    grid = coarse.reset_index()[["route", "direction", "stop_seq"]].merge(
        pd.DataFrame({"hour": range(24)}), how="cross"
    )
    grid = grid.join(fine.rename("fine"), on=["route", "direction", "stop_seq", "hour"])
    grid = grid.join(coarse.rename("coarse"), on=["route", "direction", "stop_seq"])
    grid["seg_s"] = grid["fine"].fillna(grid["coarse"])
    grid = grid.sort_values(["route", "direction", "hour", "stop_seq"])
    run = grid.groupby(["route", "direction", "hour"])["seg_s"].cumsum()
    grid["cum_s"] = run - grid["seg_s"]  # time to reach this stop, not to leave it
    # The last stop has no outgoing segment but must still be a valid destination.
    last = grid.groupby(["route", "direction", "hour"]).tail(1).copy()
    last["stop_seq"] += 1
    last["cum_s"] = last["cum_s"] + last["seg_s"]
    grid = pd.concat([grid, last], ignore_index=True)
    return grid[["route", "direction", "hour", "stop_seq", "cum_s"]]


def build_samples(events: pd.DataFrame, origin_stride: int = 3) -> pd.DataFrame:
    """Cut (origin, destination) pairs out of every trip. Target = ``travel_s``.

    Every ``origin_stride``-th event of a trip is used as an origin, paired with the
    events OFFSETS positions further on, to keep the table a manageable size.
    """
    ev = events.sort_values(["trip_id", "stop_seq"]).reset_index(drop=True)
    g = ev.groupby("trip_id")
    is_origin = g.cumcount() % origin_stride == 0
    parts = []
    for k in OFFSETS:
        part = ev.assign(to_seq=g["stop_seq"].shift(-k), to_t=g["arrived_at"].shift(-k))
        parts.append(part[is_origin].dropna(subset=["to_seq"]))
    s = pd.concat(parts, ignore_index=True)
    s = s.rename(columns={"stop_seq": "from_seq", "arrived_at": "t0"})
    s["t0"] = s["t0"].astype(float)  # same dtype as the interpolated times it is joined to
    s["to_seq"] = s["to_seq"].astype(int)
    s["travel_s"] = s["to_t"] - s["t0"]
    s["n_segments"] = s["to_seq"] - s["from_seq"]
    s["hour"] = (s["t0"] % 86400 // 3600).astype(int)
    s["weekday_proxy"] = weekday_proxy(s["service_day"])
    return s.drop(columns=["to_t", "stop_id"])


def add_bus_ahead(samples: pd.DataFrame, dense: pd.DataFrame) -> pd.DataFrame:
    """Add the travel time of the last bus that finished the same stretch before t0.

    Only buses that reached the destination strictly before the prediction time are
    eligible, so this uses nothing a live system wouldn't know at that moment.
    """
    right = dense.rename(
        columns={"stop_seq": "to_seq", "arrived_at": "ahead_to_t", "trip_id": "ahead_trip"}
    ).sort_values("ahead_to_t")
    m = pd.merge_asof(
        samples.sort_values("t0"),
        right,
        left_on="t0",
        right_on="ahead_to_t",
        by=[*KEYS, "to_seq"],
        allow_exact_matches=False,
    )
    start = dense.rename(
        columns={"trip_id": "ahead_trip", "stop_seq": "from_seq", "arrived_at": "ahead_from_t"}
    )[["ahead_trip", "from_seq", "ahead_from_t"]]
    m = m.merge(start, on=["ahead_trip", "from_seq"], how="left")
    m["ahead_travel_s"] = m["ahead_to_t"] - m["ahead_from_t"]
    m["ahead_age_s"] = (m["t0"] - m["ahead_to_t"]).where(m["ahead_travel_s"].notna())
    return m.drop(columns=["ahead_trip", "ahead_to_t", "ahead_from_t"])


def add_hist_estimate(samples: pd.DataFrame, cum: pd.DataFrame) -> pd.DataFrame:
    """Historical-median estimate for each row's stretch at that hour."""
    keys = ["route", "direction", "hour"]
    a = cum.rename(columns={"stop_seq": "from_seq", "cum_s": "cum_from"})
    b = cum.rename(columns={"stop_seq": "to_seq", "cum_s": "cum_to"})
    s = samples.merge(a, on=[*keys, "from_seq"], how="left")
    s = s.merge(b, on=[*keys, "to_seq"], how="left")
    s["hist_median_s"] = s.pop("cum_to") - s.pop("cum_from")
    return s


def encode(samples: pd.DataFrame, routes: list[str], directions: list[str]) -> pd.DataFrame:
    """Feature matrix in the column order the model expects."""
    s = samples.copy()
    s["route_code"] = s["route"].map({r: i for i, r in enumerate(routes)})
    s["dir_code"] = s["direction"].map({d: i for i, d in enumerate(directions)})
    return s[FEATURES].astype(float)


def prepare(
    events: pd.DataFrame, train_days: set[int], origin_stride: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Samples with every feature attached. Segment medians come from training days only."""
    dense = dense_arrivals(events)
    cum = segment_cumulative(dense[dense["service_day"].isin(train_days)])
    samples = add_bus_ahead(build_samples(events, origin_stride), dense)
    samples = add_hist_estimate(samples, cum)
    return samples.dropna(subset=["hist_median_s"]), cum


def evaluate(test: pd.DataFrame, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """MAE and P90 absolute error (minutes) per method and horizon bucket."""
    rows = []
    actual = test["travel_s"].to_numpy()
    for name, p in preds.items():
        err = np.abs(actual - p)
        for label, lo, hi in (*HORIZONS, ("all", 1, 10_000)):
            mask = test["n_segments"].between(lo, hi).to_numpy()
            if not mask.any():
                continue
            rows.append(
                {
                    "method": name,
                    "horizon": label,
                    "rows": int(mask.sum()),
                    "mae_min": round(float(err[mask].mean()) / 60, 2),
                    "p90_min": round(float(np.quantile(err[mask], 0.9)) / 60, 2),
                }
            )
    return pd.DataFrame(rows)


def train_eta(
    events: pd.DataFrame,
    test_months: tuple[int, ...] = (3,),
    out_dir: Path | None = None,
    max_train_rows: int = 1_500_000,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Time-based split (earlier months train, later months test), fit, score, save.

    Returns the metrics table and a small info dict (row counts, bus-ahead coverage).
    """
    month = events["service_day"] // 100
    train_days = set(events.loc[~month.isin(test_months), "service_day"].unique())
    samples, cum = prepare(events, train_days)
    is_train = samples["service_day"].isin(train_days)
    train, test = samples[is_train], samples[~is_train]
    if len(train) > max_train_rows:
        train = train.sample(max_train_rows, random_state=seed)

    routes = sorted(events["route"].unique())
    directions = sorted(events["direction"].unique())
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=300,
        learning_rate=0.1,
        max_leaf_nodes=63,
        categorical_features=[0, 1],
        random_state=seed,
    )
    model.fit(encode(train, routes, directions), train["travel_s"])

    preds = {
        "historical_median": test["hist_median_s"].to_numpy(),
        "bus_ahead": test["ahead_travel_s"].fillna(test["hist_median_s"]).to_numpy(),
        "model": model.predict(encode(test, routes, directions)),
    }
    metrics = evaluate(test, preds)
    info = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_days": len(train_days),
        "test_days": int(test["service_day"].nunique()),
        "bus_ahead_coverage": round(float(test["ahead_travel_s"].notna().mean()), 3),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle = {"model": model, "cum": cum, "routes": routes, "directions": directions}
        joblib.dump(bundle, out_dir / "eta_model.joblib")
        payload = {"info": info, "metrics": metrics.to_dict(orient="records")}
        (out_dir / "eta_metrics.json").write_text(json.dumps(payload, indent=2))
    return metrics, info


def predict_eta(
    bundle: dict,
    route: str,
    direction: str,
    from_seq: int,
    to_seq: int,
    hour: int,
    weekday: int = 0,
    ahead_travel_s: float | None = None,
    ahead_age_s: float | None = None,
) -> float:
    """Predicted seconds from ``from_seq`` to ``to_seq`` for one bus."""
    row = pd.DataFrame(
        [
            {
                "route": route,
                "direction": direction,
                "from_seq": from_seq,
                "to_seq": to_seq,
                "n_segments": to_seq - from_seq,
                "hour": hour,
                "weekday_proxy": weekday,
                "ahead_travel_s": np.nan if ahead_travel_s is None else ahead_travel_s,
                "ahead_age_s": np.nan if ahead_age_s is None else ahead_age_s,
            }
        ]
    )
    row = add_hist_estimate(row, bundle["cum"])
    return float(bundle["model"].predict(encode(row, bundle["routes"], bundle["directions"]))[0])
