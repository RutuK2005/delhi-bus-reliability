import pandas as pd
import pytest

from delhi_bus_reliability import analytics


def test_headways_and_bunching(events):
    hw = analytics.flag_bunching(analytics.compute_headways(events))
    # 12 buses per stop per day -> 11 headways, 12 stops, 5 days
    assert len(hw) == 11 * 12 * 5
    bunched = hw[hw["bunched"]]
    # only bus 5 (1 min behind bus 4) is bunched, at every stop on every day
    assert set(bunched["vehicle_id"]) == {"DL1PC0005"}
    assert (bunched["prev_vehicle"] == "DL1PC0004").all()
    assert len(bunched) == 12 * 5


def test_threshold_is_configurable(events):
    hw = analytics.compute_headways(events)
    none = analytics.flag_bunching(hw, bunch_ratio=0.01)
    assert not none["bunched"].any()


def test_expected_wait_penalises_uneven_headways():
    even = pd.Series([600, 600, 600, 600])
    uneven = pd.Series([60, 1140, 60, 1140])  # same mean
    assert analytics._expected_wait_min(even) == pytest.approx(5.0)
    assert analytics._expected_wait_min(uneven) > 9


def test_summaries_run(events):
    hw = analytics.flag_bunching(analytics.compute_headways(events))
    summary = analytics.route_summary(hw)
    assert summary.loc[0, "bunched_pct"] == pytest.approx(100 * 60 / 660, abs=0.1)
    assert not analytics.by_hour(hw).empty
    assert analytics.worst_stop_hours(hw, min_headways=1).iloc[0]["bunched_pct"] > 0
    seg = analytics.segment_variability(events, min_trips=1)
    assert (seg["to_seq"] == seg["from_seq"] + 1).all()


def test_string_diagram_data(events):
    hw = analytics.flag_bunching(analytics.compute_headways(events))
    data = analytics.string_diagram_data(events, hw, "9", "up", 101)
    assert len(data["trips"]) == 12
    assert data["max_seq"] == 12
    assert len(data["bunched"]) == 12
    assert analytics.typical_day(hw, "9", "up", 6, 9) in {101, 102, 103, 201, 202}
