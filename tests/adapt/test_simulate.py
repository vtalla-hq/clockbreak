from datetime import date

import numpy as np
import pandas as pd
import pytest

from adapt.simulate import change_size, clocks, fall_back, skip_fall_back, split_check, stopped_clock
from clockbreak.config import REGIONS
from clockbreak.data import Demand
from clockbreak.features import solar_elevation
from clockbreak.windows import build_windows

CHANGE = date(2020, 11, 1)


def _known_demand(habit_size, dark_size):
    """Demand whose causes are known exactly. Returns the real history and what a stopped clock would have given."""
    hours = pd.date_range("2016-01-01", "2021-01-15", freq="h", tz="UTC")
    real, truth, temps = {}, {}, {}
    for name, r in REGIONS.items():
        temp = pd.Series(8 - 10 * np.cos(2 * np.pi * hours.day_of_year / 365) + 3 * np.sin(hours.hour / 4), index=hours)

        def mw(tz, r=r, temp=temp):
            h = np.asarray(hours.tz_convert(tz).hour)
            dark = np.clip(-solar_elevation(hours, r.lat, r.lon) / 6, 0, 1) * (h >= 12)
            habit = habit_size * (np.exp(-((h - 18) ** 2) / 8) + 0.5 * np.exp(-((h - 8) ** 2) / 4))
            return pd.Series(8000 * np.exp(habit + dark_size * dark + 0.005 * (15 - temp).clip(lower=0)), index=hours)

        real[name], truth[name], temps[name] = mw(r.tz), mw(stopped_clock(name, CHANGE)), temp
    return Demand(real, temps, "synthetic", "known", False), truth


def test_stopped_clock_matches_a_region_that_really_stopped():
    """Yukon shared BC's clock, then skipped the November 2020 fall-back for good."""
    hours = pd.date_range("2008-01-01", "2025-12-31", freq="h", tz="UTC")
    ours = hours.tz_convert(stopped_clock("BC", CHANGE)).tz_localize(None)
    assert (ours == hours.tz_convert("America/Whitehorse").tz_localize(None)).all()
    assert (ours != hours.tz_convert("America/Vancouver").tz_localize(None)).any()


def test_simulation_recovers_a_known_answer():
    data, truth = _known_demand(habit_size=0.3, dark_size=0.08)
    sim = skip_fall_back(data, CHANGE)
    assert sim.scenario.startswith("simulated:")
    for name in ("BC", "AB"):
        moment = fall_back(name, CHANGE)
        after = data.load[name].index >= moment
        pd.testing.assert_series_equal(sim.data.load[name][~after], data.load[name][~after], check_freq=False)
        miss = np.abs(np.log(sim.data.load[name] / truth[name]))[after].mean()
        size = np.abs(np.log(data.load[name] / truth[name]))[after].mean()
        assert miss < 0.15 * size  # most of a real change is reproduced
    assert sim.data.load["ON_EX_NW"] is data.load["ON_EX_NW"]


def test_demand_that_only_follows_the_sun_hardly_moves():
    data, _ = _known_demand(habit_size=0, dark_size=0)
    sim = skip_fall_back(data, CHANGE)
    np.testing.assert_allclose(sim.data.load["BC"], data.load["BC"], rtol=2e-3)


def test_split_check_tells_the_right_clock_from_the_wrong_one():
    data, _ = _known_demand(habit_size=0.3, dark_size=0.08)
    result = split_check(data, "BC", CHANGE)
    assert result["real_clock"] < 0.5 * result["old_clock"]


def test_windows_follow_the_simulated_clock_and_the_real_one_returns():
    data, _ = _known_demand(0.3, 0.08)
    sim = skip_fall_back(data, CHANGE)
    with pytest.raises(RuntimeError, match="stop"), clocks(sim.zones):
        w = build_windows(sim.data, "2020-11-10", "2020-11-10", regions=["BC"])
        assert w.rows["window_start_utc"][0] == pd.Timestamp("2020-11-10 07:00", tz="UTC")
        assert w.tabular()["local_hour"].tolist() == list(range(24))
        old = build_windows(sim.data, "2020-11-10", "2020-11-10", regions=["BC"], feature_tz=sim.old_rule)
        assert old.tabular()["local_hour"].tolist() == [23, *range(23)]
        raise RuntimeError("stop")
    w = build_windows(data, "2020-11-10", "2020-11-10", regions=["BC"])
    assert w.rows["window_start_utc"][0] == pd.Timestamp("2020-11-10 08:00", tz="UTC")


def test_a_day_without_a_clock_change_is_refused():
    with pytest.raises(ValueError, match="did not change its clocks"):
        fall_back("BC", date(2020, 11, 8))
    with pytest.raises(ValueError, match="did not change its clocks"):
        fall_back("BC", date(2026, 11, 1))  # the real skipped one


def test_change_size_is_large_by_the_sun_and_small_by_the_clock():
    """Demand is mostly habit here, so it moves a lot in real time and little on the clock."""
    data, _ = _known_demand(habit_size=0.3, dark_size=0.02)
    size = change_size(data, CHANGE, "BC")
    assert size["same_moment"] > 2 and size["same_clock"] < 0.5 * size["same_moment"]
