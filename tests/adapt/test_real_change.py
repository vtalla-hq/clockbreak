from datetime import timedelta

import mlflow
import numpy as np
import pandas as pd
import pytest

from adapt import real_change
from adapt.experiment import OLD_RULE, repair_year
from adapt.real_change import against_past, average, collect, compare, gains, judge, verdict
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


def test_the_report_averages_three_models_and_ranks_the_worst_first(monkeypatch):
    monkeypatch.setattr(real_change, "PAST", (2023, 2024, 2025))
    other = ("same-hour-last-week", "clock")
    # Ontario rises by 1 everywhere. BC beyond Ontario in 2026: (1 + 2 + 6) / 3 = 3; Alberta: 0.
    rises = {2023: (0, 0, 0), 2024: (2, 2, 2), 2025: (-1, -1, -1), 2026: (1, 2, 6)}
    scored = {}
    for year, by_model in rises.items():
        for who, bc in zip([*real_change.MAIN, other], [*by_model, 50], strict=True):
            ab = 0 if year == 2026 else bc
            scored[who, year] = _scored(year, {"BC": 1 + bc, "AB": 1 + ab, "ON_EX_NW": 1})
    rows = [(y, r, m, 3, g, g, g) for y, g in ((2023, 0.1), (2024, 0.2), (2025, 0.3), (2026, 1.5))
            for r in ("BC", "AB", "ON_EX_NW") for m in ("retrain", "shift_clock")]  # fmt: skip
    g = pd.DataFrame(rows, columns=["year", "region", "method", "days", "gain", "lo", "hi"])
    sections, page = judge(scored, against_past(g).assign(model="lightgbm", feature_set="clock"))
    text = "\n".join(sections)
    counted = [r for r in page["repairs"] if r["region"] != "ON_EX_NW" and r["method"] != "shift_clock"]
    assert page["tried"] == {"cells": len(counted), "helped": 2}
    assert page["rises"][-1] == {"year": 2026, "BC": 4, "AB": 1, "ON_EX_NW": 1, "beyond": {"BC": 3, "AB": 0}}
    assert page["verdicts"]["BC"].startswith("worse") and page["verdicts"]["AB"].startswith("within")
    assert "| BC | +3.00 | [+3.00, +3.00] | -1.00 to +2.00 | 1 of 4 | worse" in text
    assert "| Alberta | +0.00 | [+0.00, +0.00] | -1.00 to +2.00 | 2 of 4 (tied) | within" in text
    assert "| 18:00 | +3.00 | -1.00 to +2.00 | 1 of 4 | +0.00 | -1.00 to +2.00 | 2 of 4 (tied) |" in text
    assert "| BC | retrain | **+1.50** (+0.10 to +0.30) |" in text
    assert "| BC | retrain | 3 | 50% |" in text and "| Alberta | retrain | 3 |" not in text
    assert "does not mean nothing broke" in text and "1 time in 4" in text
    helped = {(r["region"], r["method"]) for r in page["repairs"] if r["helped"]}
    assert helped == {(r, "retrain") for r in ("BC", "AB", "ON_EX_NW")}


def test_a_missing_seed_year_or_repair_stops_the_report(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="planned runs are missing"):
        collect([])
    monkeypatch.setattr(real_change, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="needs one file for each"):
        real_change.repair_rows("lightgbm", "clock")
    g = pd.DataFrame({"year": [2016, 2026], "region": "BC", "method": "retrain", "days": 3, "gain": 1.0})
    with pytest.raises(SystemExit, match="missing in some year"):
        against_past(g)


def test_a_winter_scored_twice_is_refused():
    row = {"year": 2025, "window_date": pd.Timestamp("2025-11-10"), "region": "BC", "world": "real", "method": "none"}
    twice = pd.DataFrame([row | {"days": 0, "mape": 3.0}, row | {"days": 0, "mape": 4.0}])
    with pytest.raises(ValueError, match="twice"):
        gains(twice)


@pytest.mark.parametrize("change", [{"settings": "b"}, {"seed": 1}, {"train_start": "2007-01-01"}])
def test_winters_run_differently_are_not_compared(private_mlflow, change):
    mlflow.set_tracking_uri(None)
    mlflow.set_experiment("winters")

    def run(**params):
        with mlflow.start_run() as r:
            mlflow.log_params(params)
        return r.info.run_id

    same = {"settings": "a", "seed": 0}
    old, new = run(**same), run(**same, train_start="2021-01-01")
    real_change.one_setting("x", pd.DataFrame({"year": [2025, 2026], "run_id": [old, new]}))
    other = run(**{**same, "train_start": "2021-01-01"} | change)
    with pytest.raises(SystemExit, match="differ"):
        real_change.one_setting("x", pd.DataFrame({"year": [2025, 2026], "run_id": [old, other]}))
