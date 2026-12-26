import json

import numpy as np
import pytest

from baselines import gbm
from baselines.common import early_stopping_split
from baselines.gbm import LightGBMForecaster
from clockbreak.leakage import LeakError, check_forecaster
from clockbreak.windows import build_windows

SMALL = {"chunk": 5, "max_chunks": 4, "num_leaves": 15, "min_data_in_leaf": 20, "learning_rate": 0.2}


def build(data, first, last, feature_set="clock"):
    return build_windows(data, first, last, feature_set=feature_set).complete()


@pytest.fixture(scope="module")
def fitted(data):
    out = {}
    for fs in ("clock", "clock_sun"):
        out[fs] = LightGBMForecaster(fs, **SMALL)
        out[fs].fit(build(data, "2025-02-01", "2025-06-30", fs), build(data, "2025-07-01", "2025-07-31", fs))
    return out


@pytest.fixture(scope="module")
def ahead(data):
    return build_windows(data, "2025-10-30", "2025-11-05")  # spans a clock change


@pytest.mark.parametrize("feature_set", ["clock", "clock_sun"])
def test_does_not_leak(data, fitted, ahead, feature_set):
    assert check_forecaster(fitted[feature_set], data, ahead, per_region=7) == 21


def test_leak_check_would_catch_the_answer_reaching_the_trees(data, fitted, ahead, monkeypatch):
    honest = gbm._table

    def cheating(windows, level):
        x = honest(windows, level)
        rows = windows.rows.itertuples()
        x["load_7d"] = np.concatenate([windows._series[r.region].load[r.start : r.start + 24] for r in rows])
        x["load_7d"] /= np.repeat(level, 24)
        return x

    monkeypatch.setattr(gbm, "_table", cheating)
    with pytest.raises(LeakError):
        check_forecaster(fitted["clock"], data, ahead)


def test_same_seed_same_forecast_and_other_seed_differs(data, fitted, ahead):
    train, tune = build(data, "2025-02-01", "2025-06-30"), build(data, "2025-07-01", "2025-07-31")
    again, other = LightGBMForecaster(**SMALL), LightGBMForecaster(seed=1, **SMALL)
    again.fit(train, tune)
    other.fit(train, tune)
    np.testing.assert_array_equal(again.predict(ahead), fitted["clock"].predict(ahead))
    assert not np.allclose(other.predict(ahead), fitted["clock"].predict(ahead), rtol=1e-6)


def test_resume_equals_never_stopping(data, fitted, ahead, tmp_path, monkeypatch):
    train, tune = build(data, "2025-02-01", "2025-06-30"), build(data, "2025-07-01", "2025-07-31")
    real, calls = gbm.lgb.train, []

    def dies_in_third_chunk(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(gbm.lgb, "train", dies_in_third_chunk)
    with pytest.raises(KeyboardInterrupt):
        LightGBMForecaster(checkpoint_dir=tmp_path, **SMALL).fit(train, tune)
    (saved,) = tmp_path.glob("*/curve.json")
    assert len(json.loads(saved.read_text())) == 2

    resumed = LightGBMForecaster(checkpoint_dir=tmp_path, **SMALL)
    resumed.fit(train, tune)
    assert len(calls) == 3 + len(resumed.curve) - 2  # the two finished chunks weren't trained again
    assert resumed.curve == fitted["clock"].curve
    np.testing.assert_array_equal(resumed.predict(ahead), fitted["clock"].predict(ahead))


def test_a_checkpoint_from_other_data_is_not_used(data, tmp_path):
    for last in ("2025-04-30", "2025-05-01"):
        LightGBMForecaster(checkpoint_dir=tmp_path, **SMALL).fit(
            build(data, "2025-02-01", last), build(data, "2025-07-01", "2025-07-10")
        )
    assert len(list(tmp_path.iterdir())) == 2


def test_saved_model_matches_and_rows_stand_alone(data, fitted, tmp_path):
    model = fitted["clock_sun"]
    ahead = build_windows(data, "2025-10-30", "2025-11-05", feature_set="clock_sun")
    want = model.predict(ahead)
    model.save(tmp_path)
    loaded = LightGBMForecaster.load(tmp_path)
    assert loaded.feature_set == "clock_sun"
    np.testing.assert_array_equal(loaded.predict(ahead), want)
    alone = [model.predict(ahead.subset(np.arange(len(ahead)) == i))[0] for i in range(len(ahead))]
    np.testing.assert_array_equal(alone, want)


def test_early_stopping_never_sees_the_scored_period(data):
    train = build(data, "2024-02-01", "2025-12-31")
    fit, held = early_stopping_split(train, None)
    assert fit.rows["window_date"].max() < held.rows["window_date"].min()
    assert held.rows["window_date"].max() == train.rows["window_date"].max()
    assert len(fit) + len(held) == len(train)
