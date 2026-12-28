from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from adapt.experiment import OLD_RULE, repair_year
from adapt.real_change import average, compare, gains, verdict
from adapt.reference import TinyNet
from clockbreak.data import load_demand
from clockbreak.evaluate import get_period, november_change


def test_only_a_rise_above_every_ordinary_year_counts():
    assert verdict(1.51, [-2, 0.3, 1.5]).startswith("worse")
    assert verdict(1.5, [-2, 0.3, 1.5]).startswith("within")
    assert verdict(-9, [-2, 0.3, 1.5]).startswith("within")


def _scored(year, rise, first_week=0.0):
    p, rows = get_period(f"nov-{year}", None), []
    for region, up in rise.items():
        for day in pd.date_range(p.first_day, p.last_day):
            age = (day - pd.Timestamp(p.change)).days
            ape = 3 + (up if age > 0 else 0) + (first_week if 0 < age <= 7 and region == "BC" else 0)
            rows += [(region, day, h, h, 99 if age == 0 else ape) for h in range(24)]
    return pd.DataFrame(rows, columns=["region", "window_date", "step", "local_hour", "ape"])


def test_rise_beyond_ontario_of_averaged_models():
    both = average([_scored(2026, {"BC": 2, "ON_EX_NW": 1}), _scored(2026, {"BC": 4, "ON_EX_NW": 1})])
    assert compare(both, 2026).loc[("BC", -1), "jump_minus_ontario"] == pytest.approx(2)
    early = _scored(2026, {"BC": 0, "ON_EX_NW": 0}, first_week=4)
    assert compare(early, 2026, 7).loc[("BC", -1), "jump"] == pytest.approx(4)
    assert compare(early, 2026).loc[("BC", -1), "jump"] == pytest.approx(1)


def test_runs_that_scored_different_hours_cannot_be_averaged():
    a = _scored(2026, {"BC": 2})
    with pytest.raises(ValueError):
        average([a, a.iloc[1:]])


def test_gain_covers_the_14_days_after_a_repair_goes_live():
    rows = []
    for age in range(1, 52):
        day = pd.Timestamp(november_change(2026) + timedelta(days=age))
        rows.append((2026, day, "BC", "real", "none", 0, 5.0))
        rows.append((2026, day, "BC", "simulated", "none", 0, 50.0))
        if age >= 7 + 4:
            rows.append((2026, day, "BC", "real", "retrain", 7, 4.0 if age < 7 + 4 + 14 else -100.0))
    d = pd.DataFrame(rows, columns=["year", "window_date", "region", "world", "method", "days", "mape"])
    row = gains(d).iloc[0]
    assert (row["gain"], row["lo"], row["hi"]) == pytest.approx((1, 1, 1))
    with pytest.raises(ValueError):
        gains(d[~((d["method"] == "retrain") & (d["window_date"] == "2026-11-15"))])


def test_the_real_2026_change_has_one_version_and_its_old_clock_is_an_hour_off(staged, private_mlflow):
    data = load_demand(staged, unseal=True)
    start = pd.Timestamp("2025-06-01").date()
    data.load.update({r: s[: pd.Timestamp("2026-12-24", tz="UTC")] for r, s in data.load.items()})
    out = repair_year(TinyNet, data, 2026, methods=("none", "shift_clock"), train_start=start, pred_dir=private_mlflow)
    assert set(out["world"]) == {"real"}
    mean = out.groupby(["region", "method"])["mape"].mean()
    for region in OLD_RULE:
        assert not np.isclose(mean[region, "none"], mean[region, "shift_clock"])
    assert mean["ON_EX_NW", "none"] == pytest.approx(mean["ON_EX_NW", "shift_clock"])
