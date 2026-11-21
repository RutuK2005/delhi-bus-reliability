import pandas as pd

from delhi_bus_reliability.events import COLUMNS, clean_events


def _trip(times, trip="t1", seqs=None, vehicle="DL 1"):
    seqs = seqs or list(range(1, len(times) + 1))
    return pd.DataFrame(
        [(101, "534", "up", vehicle, trip, s, "", t) for s, t in zip(seqs, times, strict=True)],
        columns=COLUMNS,
    )


def test_drops_out_of_order_and_duplicates():
    df = pd.concat([_trip([100, 200, 150, 300, 400, 500]), _trip([200], seqs=[2])])
    out, stats = clean_events(df)
    assert stats["duplicates"] == 1
    assert stats["out_of_order"] == 1
    assert out["arrived_at"].tolist() == [100, 200, 300, 400, 500]
    assert out["vehicle_id"].iloc[0] == "DL1"


def test_drops_short_trips():
    df = pd.concat([_trip([1, 2, 3, 4, 5]), _trip([1, 2], trip="stub")])
    out, stats = clean_events(df)
    assert set(out["trip_id"]) == {"t1"}
    assert stats["short_trips"] == 2


def test_day_wrap_after_midnight():
    df = _trip([86000, 86300, 100, 400, 700])
    out, _ = clean_events(df)
    assert out["arrived_at"].tolist() == [86000, 86300, 86500, 86800, 87100]
