from datetime import date

import numpy as np
import pandas as pd
import pytest

from adapt import drift
from adapt.experiment import drift_table


def _year(year, rise=1.0, seed=None, regions=("BC", "AB")):
    """Daily errors around 3%. `rise` multiplies them from the November change on."""
    rng = np.random.default_rng(year if seed is None else seed)
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    change = pd.Timestamp(_change(year))
    return pd.concat([
        pd.DataFrame({"window_date": days, "region": r, "year": year,
                      "mape": 3 * np.exp(rng.normal(0, 0.3, len(days))) * np.where(days >= change, rise, 1)})
        for r in regions
    ])  # fmt: skip


def _change(year):
    from clockbreak.evaluate import november_change

    return november_change(year)


def _z(daily):
    return drift.daily_z(daily.rename(columns={"mape": "ape"}))


def test_a_bigger_break_is_caught_sooner_and_publication_lag_counts():
    slow, fast = (_z(_year(2020, rise, seed=1))["BC"] for rise in (1.5, 3))
    change = _change(2020)
    delays = [drift.detection_delay(z, change, 10, "BC") for z in (slow, fast)]
    assert 3 <= delays[1] < delays[0]
    assert drift.detection_delay(fast, change, 10, "AB") == delays[1] - 1  # BC takes 48 h to publish, Alberta 2 h
    assert drift.detection_delay(fast, change, 1e9, "BC") is None


def test_z_uses_only_the_past():
    d = _year(2020)
    cut = pd.Timestamp("2020-08-01")
    changed = d.assign(mape=np.where(d["window_date"] > cut, 99, d["mape"]))
    pd.testing.assert_frame_equal(_z(d)[:cut], _z(changed)[:cut])
    assert _z(d)["BC"].first_valid_index() > pd.Timestamp("2020-02-20")


def test_alarm_adds_up_and_starts_again():
    z = pd.Series(1.5, index=pd.date_range("2020-01-01", periods=10))
    assert [d.day for d in drift.alarms(z, 3.5)] == [4, 8]
    assert drift.alarms(z * 0, 3.5) == []


def test_threshold_meets_the_target_and_not_by_a_wide_margin():
    zs = [_z(_year(y))[r] for y in range(2010, 2018) for r in ("BC", "AB")]
    h = drift.calibrate(zs)
    assert drift.alarms_per_year(zs, h) <= drift.TARGET < drift.alarms_per_year(zs, h - 0.5)


def test_threshold_never_sees_the_year_it_is_judged_on():
    real = pd.concat([_year(y) for y in range(2015, 2020)]).assign(world="real")
    sim = pd.concat([_year(y, rise=3) for y in range(2015, 2020)]).assign(world="simulated")
    before = drift_table(pd.concat([real, sim])).set_index(["year", "region"])
    wild = real.assign(mape=np.where((real["year"] == 2018) & (real["window_date"].dt.month == 6), 60, real["mape"]))
    after = drift_table(pd.concat([wild, sim])).set_index(["year", "region"])
    assert list(before.index.get_level_values(0).unique()) == [2018, 2019]
    assert before.loc[2018, "threshold"].tolist() == after.loc[2018, "threshold"].tolist()
    assert after.loc[(2018, "BC"), "false_alarms"] > before.loc[(2018, "BC"), "false_alarms"]
    assert after.loc[(2019, "BC"), "threshold"] > before.loc[(2019, "BC"), "threshold"]
    assert before["delay_simulated"].notna().all()


def test_impossible_target_is_an_error():
    z = pd.Series(1000.0, index=pd.date_range("2020-01-01", periods=300))
    with pytest.raises(ValueError, match="no threshold"):
        drift.calibrate([z])


def test_change_date_helper():
    assert _change(2020) == date(2020, 11, 1)
