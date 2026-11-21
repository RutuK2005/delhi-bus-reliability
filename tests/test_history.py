import zipfile
from pathlib import Path

import pandas as pd

from delhi_bus_reliability import history


def _sheet(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["Node", "Number", "Route", "Time"])
    df.insert(0, "Unnamed: 0", range(len(df)))
    return df


def _write_zip(tmp_path: Path, sheets: dict[str, pd.DataFrame]) -> Path:
    path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for name, df in sheets.items():
            xlsx = tmp_path / "sheet.xlsx"
            df.drop(columns="Unnamed: 0").to_excel(xlsx)
            zf.write(xlsx, name)
    return path


def test_parse_time():
    s = pd.Series(["05:17:17:000", "21:59:58:600"])
    assert history.parse_time(s).tolist() == [19037, 79199]


def test_load_history_splits_trips_and_cleans(tmp_path):
    up = [(i, "DL1PC 0001", "up", f"08:{i:02d}:00:000") for i in range(1, 7)]
    down = [(i, "DL1PC 0001", "down", f"09:{i:02d}:00:000") for i in range(1, 7)]
    # Second bus: a duplicated row, then it goes quiet for an hour and restarts mid-route.
    other = [(i, "dl1pc0002", "up", f"08:{10 + i:02d}:00:000") for i in range(1, 7)]
    other.insert(3, other[2])
    later = [(i, "dl1pc0002", "up", f"09:{30 + i:02d}:00:000") for i in range(7, 13)]
    zip_path = _write_zip(
        tmp_path,
        {
            "Month_1/534/Day3.xlsx": _sheet(up + down + other + later),
            "Month_2/425/Day1.xlsx": _sheet(up),
        },
    )

    ev, stats = history.load_history(zip_path)

    assert stats["duplicates"] == 1
    assert sorted(ev["service_day"].unique()) == [103, 201]
    day = ev[ev["service_day"] == 103]
    assert set(day["vehicle_id"]) == {"DL1PC0001", "DL1PC0002"}
    # bus 1: up + down; bus 2: split by the hour-long gap
    assert day["trip_id"].nunique() == 4
    assert (day.groupby("trip_id")["stop_seq"].size() == 6).all()


def test_download_uses_cache(tmp_path, monkeypatch):
    cached = tmp_path / "dataset.zip"
    cached.write_bytes(b"zip")

    def boom(*args, **kwargs):
        raise AssertionError("should not hit the network")

    monkeypatch.setattr(history.requests, "get", boom)
    assert history.download_history(cached) == cached
