"""No input may use demand that was not published at issue time, and the check must catch it when one does."""

import numpy as np
import pandas as pd
import pytest

from baselines.naive import SameHourLastWeek, SameHourYesterday
from clockbreak import config, windows
from clockbreak.forecaster import Forecaster
from clockbreak.leakage import LeakError, check_forecaster, wreck_unpublished
from clockbreak.windows import HORIZON, build_windows


class UsesEverything(Forecaster):
    """Adds up every input a model is allowed to read, so a leak in any of them moves the answer."""

    name = "uses-everything"

    def fit(self, train, tune): ...

    def predict(self, w):
        table = w.tabular().fillna(0).sum(axis=1).to_numpy().reshape(len(w), HORIZON)
        past = np.array([np.nansum(w.history(i)[0]) + np.nansum(w.history(i)[1]) for i in range(len(w))])
        lags = sum(np.nan_to_num(w.lagged(d)) for d in range(1, 15))
        return table + past[:, None] + lags


class Cheats(Forecaster):
    name = "cheats"

    def fit(self, train, tune): ...

    def predict(self, w):
        rows = w.rows.itertuples()
        return np.array([w._series[r.region].load[r.start : r.start + HORIZON] for r in rows])


@pytest.fixture(scope="module")
def some_windows(data):
    return build_windows(data, "2025-10-30", "2025-11-05")  # spans a clock change


@pytest.mark.parametrize("feature_set", ["clock", "clock_sun"])
def test_no_input_uses_unpublished_demand(data, some_windows, feature_set):
    assert check_forecaster(UsesEverything(feature_set), data, some_windows, per_region=7) == 21


@pytest.mark.parametrize("model", [SameHourYesterday(), SameHourLastWeek()])
def test_baselines_do_not_leak(data, some_windows, model):
    check_forecaster(model, data, some_windows, per_region=7)


def test_check_catches_a_model_that_reads_the_answer(data, some_windows):
    with pytest.raises(LeakError):
        check_forecaster(Cheats(), data, some_windows)


@pytest.mark.parametrize("region", list(config.REGIONS))
def test_check_catches_a_cutoff_one_hour_too_late(data, some_windows, region, monkeypatch):
    """The leak most likely to happen by accident: an off-by-one in the window builder."""
    one_late = windows.ISSUE_LEAD_HOURS - 1
    monkeypatch.setattr(windows, "ISSUE_LEAD_HOURS", one_late)
    only = some_windows.subset(some_windows.rows["region"] == region)
    with pytest.raises(LeakError):
        check_forecaster(UsesEverything(), data, only)


def test_training_windows_do_not_use_demand_published_later(data):
    moment = pd.Timestamp("2025-06-10 12:00", tz="UTC")
    clean, wrecked = (
        build_windows(d, "2025-05-20", "2025-06-12", published_by=moment)
        for d in (data, wreck_unpublished(data, moment))
    )
    np.testing.assert_array_equal(clean.targets(), wrecked.targets())
    pd.testing.assert_frame_equal(clean.tabular(), wrecked.tabular())
    # Without the filter the same comparison does differ, so it can fail.
    late = [build_windows(d, "2025-06-10", "2025-06-10").targets() for d in (data, wreck_unpublished(data, moment))]
    assert not np.array_equal(*late)
