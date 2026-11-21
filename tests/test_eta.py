import joblib

from delhi_bus_reliability import eta


def test_build_samples_targets(events):
    s = eta.build_samples(events, origin_stride=1)
    assert (s["travel_s"] > 0).all()
    assert (s["n_segments"] == s["to_seq"] - s["from_seq"]).all()
    assert s["n_segments"].max() == 10  # 12 stops: offset 13 runs off the end and is dropped


def test_dense_arrivals_interpolates_missing_stop(events):
    one = events[events["trip_id"] == events["trip_id"].iloc[0]]
    gappy = one[one["stop_seq"] != 5]
    d = eta.dense_arrivals(gappy)
    t = d.set_index("stop_seq")["arrived_at"]
    assert t[5] == (t[4] + t[6]) / 2


def test_bus_ahead_uses_only_the_past(events):
    dense = eta.dense_arrivals(events)
    s = eta.add_bus_ahead(eta.build_samples(events), dense)
    known = s.dropna(subset=["ahead_travel_s"])
    assert len(known) > 0.8 * len(s)
    # the bus ahead must have reached the destination before the prediction time
    assert (known["ahead_age_s"] > 0).all()
    # first bus of each day has nobody ahead
    first = s[s["vehicle_id"] == "DL1PC0000"]
    assert first["ahead_travel_s"].isna().all()


def test_train_eta_end_to_end(events, tmp_path):
    metrics, info = eta.train_eta(events, test_months=(2,), out_dir=tmp_path)
    assert info["train_days"] == 3 and info["test_days"] == 2
    assert set(metrics["method"]) == {"historical_median", "bus_ahead", "model"}
    assert set(metrics["horizon"]) == {"1-5", "6-15", "all"}  # no 16+ stretches in 12 stops
    assert (tmp_path / "eta_metrics.json").exists()
    bundle = joblib.load(tmp_path / "eta_model.joblib")
    secs = eta.predict_eta(bundle, "9", "up", 2, 8, hour=6)
    assert 0 < secs < 3600
