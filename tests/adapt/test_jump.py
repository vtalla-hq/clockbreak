from datetime import date

import numpy as np
import pandas as pd
import pytest

from adapt.jump import ALL_HOURS, jump_table, normal_range, november, parse_years
from baselines.naive import SameHourLastWeek
from clockbreak.data import load_demand
from clockbreak.evaluate import SealedError

CHANGE, FIRST, LAST = date(2025, 11, 2), date(2025, 10, 5), date(2025, 11, 30)


def _scored(extra):
    """Ontario rises by 1 point after the change. BC does too, plus `extra` points at 18:00 only."""
    rng = np.random.default_rng(0)
    rows = []
    for day in pd.date_range(FIRST, LAST):
        shared, after = rng.normal(0, 1), day > pd.Timestamp(CHANGE)
        for region in ("BC", "ON_EX_NW"):
            for hour in range(24):
                ape = 5 + shared + after + (extra if after and region == "BC" and hour == 18 else 0)
                rows.append((region, day, hour, ape if day != pd.Timestamp(CHANGE) else 1000))
    return pd.DataFrame(rows, columns=["region", "window_date", "local_hour", "ape"])


def test_jump_is_found_at_its_hour_and_the_change_day_is_ignored():
    t = jump_table(_scored(3), CHANGE, FIRST, LAST).set_index(["region", "local_hour"])
    assert t.loc[("BC", 18), "jump_minus_ontario"] == pytest.approx(3)
    assert t.loc[("BC", 12), "jump_minus_ontario"] == pytest.approx(0)
    assert t.loc[("BC", ALL_HOURS), "jump_minus_ontario"] == pytest.approx(3 / 24)
    assert t["mape_after"].max() < 20
    # Both regions share every bad day, so the paired range has no width although each jump's own range does.
    row = t.loc[("BC", 18)]
    assert row["jump_minus_ontario_hi"] - row["jump_minus_ontario_lo"] < 1e-9 < 0.1 < row["jump_hi"] - row["jump_lo"]


def test_a_past_november_matches_the_harness(data, private_mlflow):
    import mlflow

    t = november(SameHourLastWeek(), data, 2025, private_mlflow / "out")
    run = mlflow.get_run(t["run_id"].iloc[0]).data.metrics
    whole = t[t["local_hour"] == ALL_HOURS].set_index("region")
    for key in ("jump", "jump_lo", "jump_minus_ontario", "jump_minus_ontario_hi"):
        assert whole.loc["AB", key] == pytest.approx(run[f"AB.{key}"])
    assert len(t) == 3 * 25


def test_november_2026_is_sealed_but_runs_on_unsealed_synthetic_data(data, staged, private_mlflow):
    with pytest.raises(SealedError):
        november(SameHourLastWeek(), data, 2026, private_mlflow)
    t = november(SameHourLastWeek(), load_demand(staged, unseal=True), 2026, private_mlflow)
    assert np.isfinite(t.loc[t["region"] == "BC", "jump_minus_ontario"]).all()


def test_normal_range_counts_years_that_look_like_news():
    base = {"model": "m", "feature_set": "clock", "region": "BC", "local_hour": ALL_HOURS}
    past = pd.DataFrame([
        base | {"year": 2020, "jump_minus_ontario": 2.0, "jump_minus_ontario_lo": 1, "jump_minus_ontario_hi": 3},
        base | {"year": 2021, "jump_minus_ontario": -1.0, "jump_minus_ontario_lo": -2, "jump_minus_ontario_hi": 1},
    ])  # fmt: skip
    r = normal_range(past).iloc[0]
    assert (r["years"], r["lowest"], r["highest"], r["range_excludes_zero"]) == (2, -1, 2, 1)


def test_years():
    assert parse_years("2015-2017") == [2015, 2016, 2017] and parse_years("2020") == [2020]
