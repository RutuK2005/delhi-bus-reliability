import pandas as pd
import pytest
import requests
from conftest import BASE_TS, make_feed

from delhi_bus_reliability import live

VEHICLES = [
    {"vehicle_id": "DL1PC1", "trip_id": "T1", "lat": 28.63, "lon": 77.22, "timestamp": BASE_TS},
    {"vehicle_id": "DL1PC2", "trip_id": None, "lat": 28.64, "lon": 77.21, "timestamp": BASE_TS},
]


class FakeResponse:
    def __init__(self, status: int, content: bytes = b""):
        self.status_code = status
        self.content = content


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_parse_vehicle_positions():
    df = live.parse_vehicle_positions(make_feed(VEHICLES), fetched_at=BASE_TS + 5)
    assert df["vehicle_id"].tolist() == ["DL1PC1", "DL1PC2"]
    assert df["trip_id"].iloc[0] == "T1" and pd.isna(df["trip_id"].iloc[1])
    assert df["lat"].iloc[0] == pytest.approx(28.63)
    assert (df["timestamp"] == BASE_TS).all()


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.delenv("OTD_API_KEY", raising=False)
    with pytest.raises(live.FeedError, match="OTD_API_KEY"):
        live.get_api_key()


def test_fetch_retries_with_backoff():
    session = FakeSession(
        [
            requests.ConnectionError("https://x?key=SECRET"),
            FakeResponse(503),
            FakeResponse(200, b"ok"),
        ]
    )
    sleeps = []
    assert live.fetch_feed("SECRET", session=session, sleep=sleeps.append) == b"ok"
    assert sleeps == [2.0, 4.0]


def test_fetch_gives_up_without_leaking_key():
    session = FakeSession([requests.Timeout("https://x?key=SECRET")] * 4)
    with pytest.raises(live.FeedError) as err:
        live.fetch_feed("SECRET", session=session, sleep=lambda s: None)
    assert "SECRET" not in str(err.value)
    assert session.calls == 4


def test_rejected_key_is_not_retried():
    session = FakeSession([FakeResponse(403)])
    with pytest.raises(live.FeedError, match="rejected"):
        live.fetch_feed("bad", session=session, sleep=lambda s: None)
    assert session.calls == 1


def test_poll_writes_partitioned_parquet_and_respects_min_interval(tmp_path):
    sleeps = []
    n = live.poll(
        "k",
        interval_s=5,
        max_polls=2,
        root=tmp_path,
        fetch=lambda key: make_feed(VEHICLES),
        sleep=sleeps.append,
    )
    assert n == 2
    assert len(sleeps) == 1 and 19 < sleeps[0] <= 20  # clamped up to 20 s
    assert list(tmp_path.glob("date=*/*.parquet"))
    positions = live.read_positions(tmp_path)
    # the same (vehicle, timestamp) seen in two polls is stored once
    assert len(positions) == 2
    assert len(live.latest_snapshot(tmp_path)) == 2


def test_read_positions_empty(tmp_path):
    assert live.read_positions(tmp_path).empty
