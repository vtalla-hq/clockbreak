import numpy as np
import pandas as pd
import pytest

from clockbreak.config import REGIONS
from clockbreak.windows import build_windows


def test_history_ends_exactly_at_the_published_cutoff(data):
    w = build_windows(data, "2025-06-10", "2025-06-10")
    for i, row in w.rows.iterrows():
        midnight = pd.Timestamp("2025-06-10", tz=REGIONS[row["region"]].tz)
        last = midnight - pd.Timedelta(hours=6 + REGIONS[row["region"]].lag_hours + 1)
        expected = data.load[row["region"]].loc[:last].iloc[-336:]
        np.testing.assert_allclose(w.history(i)[0], expected.astype("float32"))
        np.testing.assert_allclose(w.target(i), data.load[row["region"]].loc[midnight:].iloc[:24])


def test_same_clock_hour_survives_both_clock_changes(data):
    # Windows from before to after each Ontario change; yesterday's 18:00 is 23 or 25 hours back, not 24.
    for day in ("2025-03-10", "2025-11-03"):
        w = build_windows(data, day, day, regions=["ON_EX_NW"])
        want = pd.Timestamp(day, tz="America/Toronto") - pd.DateOffset(days=7) + pd.DateOffset(hours=18)
        assert w.lagged(7)[0, 18] == data.load["ON_EX_NW"][want.tz_convert("UTC")]
        assert w.tabular()["local_hour"].tolist() == list(range(24))


def test_lagged_is_missing_until_published(data):
    w = build_windows(data, "2025-06-10", "2025-06-10", regions=["BC"])
    assert np.isnan(w.lagged(1)).all() and np.isnan(w.lagged(2)).all()
    three = w.lagged(3)[0]  # issue 18:00 minus 48 hours: 18:00 two days before the window day minus one
    assert not np.isnan(three[:18]).any() and np.isnan(three[18:]).all()


def test_clock_inputs_hold_nothing_about_the_sun_or_utc(data):
    """The clock-only arm must look the same on both sides of the 2026 change; the sun arm must not."""

    def hours(feature_set, region):
        days = [build_windows(data, d, d, regions=[region], feature_set=feature_set) for d in
                ("2026-10-31", "2026-11-01")]  # fmt: skip
        skip = [days[0].feature_names.index(c) for c in days[0].feature_names if c.startswith(("dow", "doy", "is_"))]
        return [np.delete(d.future_x(0), skip, axis=1) for d in days]

    a, b = hours("clock", "BC")
    np.testing.assert_allclose(a, b, atol=1e-6)
    names = build_windows(data, "2026-10-31", "2026-10-31", feature_set="clock_sun").feature_names
    utc = names.index("utc_sin")
    ontario = build_windows(data, "2026-11-01", "2026-11-02", regions=["ON_EX_NW"], feature_set="clock_sun")
    bc = build_windows(data, "2026-11-01", "2026-11-02", regions=["BC"], feature_set="clock_sun")
    assert not np.allclose(ontario.future_x(0)[:, utc], ontario.future_x(1)[:, utc])
    np.testing.assert_allclose(bc.future_x(0)[:, utc], bc.future_x(1)[:, utc])


def test_feature_tz_keeps_the_old_clock_rule(data):
    day = "2026-11-20"
    kw = dict(regions=["BC"])
    new = build_windows(data, day, day, **kw).tabular()["local_hour"].to_numpy()
    old = build_windows(data, day, day, feature_tz={"BC": "America/Los_Angeles"}, **kw).tabular()["local_hour"]
    assert ((new - old.to_numpy()) % 24 == 1).all()


def test_actual_weather_only_appears_when_asked_for(data):
    assert "temp_c" not in build_windows(data, "2025-06-10", "2025-06-10").feature_names
    w = build_windows(data, "2025-06-10", "2025-06-10", weather="actual_optimistic", regions=["AB"])
    want = data.temp["AB"].loc[pd.Timestamp("2025-06-10", tz="America/Edmonton") :].iloc[:24]
    np.testing.assert_allclose(w.future_x(0)[:, w.feature_names.index("temp_c")], want, rtol=1e-5)


def test_published_by_drops_windows_still_in_the_pipeline(data):
    moment = pd.Timestamp("2025-06-10 12:00", tz="UTC")
    w = build_windows(data, "2025-06-01", "2025-06-12", published_by=moment)
    last = w.rows.groupby("region")["window_date"].max().dt.day
    # BC: day 7 ends 07:00 UTC on the 8th, plus 48 h = 07:00 on the 10th.
    assert last.to_dict() == {"AB": 9, "BC": 7, "ON_EX_NW": 8}


def test_targets_are_hidden_while_predicting(data):
    w = build_windows(data, "2025-06-10", "2025-06-10")
    assert w.targets().shape == (3, 24)
    with pytest.raises(RuntimeError, match="hidden"):
        w.without_targets().targets()
