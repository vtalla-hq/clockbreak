from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from clockbreak.config import REGIONS
from clockbreak.data import load_demand, local_midnight
from clockbreak.features import solar_elevation


def test_bc_and_alberta_stop_changing_clocks_and_ontario_does_not():
    def shift(tz):
        days = [pd.Timestamp(d, tz=tz).utcoffset() for d in ("2026-10-31", "2026-11-02")]
        return days[1] - days[0]

    assert shift(REGIONS["BC"].tz) == shift(REGIONS["AB"].tz) == timedelta(0)
    assert shift(REGIONS["ON_EX_NW"].tz) == timedelta(hours=-1)


def test_sealed_load_has_no_demand_from_1_november_2026(data, staged):
    for name, s in data.load.items():
        first_sealed = local_midnight(date(2026, 11, 1), REGIONS[name].tz)
        assert s.index[-1] == first_sealed - pd.Timedelta(hours=1)
    # The files do hold later (synthetic) rows, so the check above is not passing on an empty tail.
    assert load_demand(staged, unseal=True).load["BC"].index[-1] > first_sealed


def test_newest_version_wins_and_ontario_leaves_out_northwest(data, staged):
    raw = pd.read_parquet(staged / "load.parquet")
    hour = pd.Timestamp("2025-06-01 12:00")
    rows = raw[raw["hour_start_utc"] == hour]
    newest = rows.sort_values("fetched_at_utc").groupby("region")["load_mw"].last()
    assert (rows["region"] == "BC").sum() == 2
    at = hour.tz_localize("UTC")
    assert data.load["BC"][at] == pytest.approx(newest["BC"])
    assert data.load["ON_EX_NW"][at] == pytest.approx(newest["ON"] - newest["ON_NORTHWEST"])


def test_rows_for_hours_not_finished_when_fetched_are_dropped(staged, tmp_path):
    raw = pd.read_parquet(staged / "load.parquet")
    late = raw[(raw["region"] == "AB") & (raw["hour_start_utc"] == pd.Timestamp("2025-06-01 12:00"))]
    early = pd.Timestamp("2025-06-01 12:30")  # AESO files list hours that have not happened yet
    raw.loc[late.index, "fetched_at_utc"] = early
    raw.to_parquet(tmp_path / "load.parquet")
    assert np.isnan(load_demand(tmp_path).load["AB"][pd.Timestamp("2025-06-01 12:00", tz="UTC")])


def test_real_and_synthetic_rows_cannot_be_mixed(staged, tmp_path):
    raw = pd.read_parquet(staged / "load.parquet")
    raw.loc[0, "source"] = "bch"
    raw.to_parquet(tmp_path / "load.parquet")
    with pytest.raises(ValueError, match="mixes"):
        load_demand(tmp_path)


def test_sun_height_at_solar_noon_matches_geometry():
    lat = REGIONS["ON_EX_NW"].lat
    for day, tilt in (("2025-06-21", 23.44), ("2025-12-21", -23.44), ("2025-03-20", 0.0)):
        hours = pd.date_range(day, periods=24 * 60, freq="min", tz="UTC")
        top = solar_elevation(hours, lat, REGIONS["ON_EX_NW"].lon, minutes=0)
        assert top.max() == pytest.approx(90 - lat + tilt, abs=0.4)
        noon = hours[top.argmax()]  # solar noon near 17:18 UTC at 79.4 W, give or take 17 minutes over the year
        assert abs((noon - pd.Timestamp(f"{day} 17:18", tz="UTC")).total_seconds()) < 17 * 60
