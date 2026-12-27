from datetime import date

import numpy as np
import pandas as pd
import pytest

from adapt.experiment import USABLE_AFTER, damage_by_age, drift_year, recovery_table, repair_year, right_away_table
from adapt.reference import TinyNet
from clockbreak import predictions
from clockbreak.config import ISSUE_LEAD_HOURS, REGIONS
from clockbreak.data import load_demand
from clockbreak.evaluate import SealedError, november_change
from clockbreak.synthetic import write_synthetic


def _daily(noise=0.0):
    """Real winter 3%. The change costs 2 points. Retraining gains 1.5, of which 0.5 it gains anyway."""
    rng, rows = np.random.default_rng(0), []
    level = {("real", "none", 0): 3, ("real", "retrain", 7): 2.5, ("simulated", "none", 0): 5,
             ("simulated", "retrain", 7): 3.5}  # fmt: skip
    for year in range(2015, 2021):
        for day in pd.date_range(f"{year}-11-02", periods=50):
            for (world, method, days), v in level.items():
                rows.append((year, day, "BC", world, method, days, v + rng.normal(0, noise)))
    return pd.DataFrame(rows, columns=["year", "window_date", "region", "world", "method", "days", "mape"])


def test_recovered_share_leaves_out_what_a_repair_gains_anyway():
    row = recovery_table(_daily(), draws=50).set_index("method").loc["retrain"]
    assert (row["damage"], row["gain"], row["net"], row["recovered"]) == pytest.approx((2, 1.5, 1, 50))


def test_right_away_scores_only_the_two_weeks_after_a_repair_goes_live():
    d = _daily()
    age = (d["window_date"] - d["year"].map({y: pd.Timestamp(november_change(y)) for y in range(2015, 2021)})).dt.days
    d.loc[~age.between(11, 24), "mape"] = 1000  # 7 days of data: in use from day 11
    row = right_away_table(d, draws=20).set_index("method").loc["retrain"]
    assert (row["damage"], row["net"], row["scored"]) == (pytest.approx(2), pytest.approx(1), "11-24")


def test_damage_by_age_finds_when_the_damage_fades():
    d = _daily()
    d = d[d["method"] == "none"]
    age = (d["window_date"] - d["year"].map({y: pd.Timestamp(november_change(y)) for y in range(2015, 2021)})).dt.days
    d.loc[(age > 14) & (d["world"] == "simulated"), "mape"] = 3
    assert damage_by_age(d, draws=20)["damage"].tolist() == pytest.approx([2, 2, 2, 0, 0])


def test_ranges_hold_the_truth_and_no_share_is_given_without_damage():
    row = recovery_table(_daily(noise=1), draws=300).set_index("method").loc["retrain"]
    assert row["recovered_lo"] < 50 < row["recovered_hi"]
    d = _daily(noise=1)
    d.loc[(d["world"] == "simulated"), "mape"] -= 2
    assert np.isnan(recovery_table(d, draws=300).set_index("method").loc["retrain", "recovered"])


def test_repair_and_drift_end_to_end_on_synthetic_data(private_mlflow):
    data = load_demand(write_synthetic(private_mlflow / "staged", start="2023-01-01"))
    before = dict(REGIONS)
    out = repair_year(TinyNet, data, 2025, days=(3, 7), train_start=date(2024, 1, 1), pred_dir=private_mlflow / "p")
    assert dict(REGIONS) == before
    seen = set(out[["world", "method", "days"]].itertuples(index=False, name=None))
    methods = {("none", 0), ("shift_clock", 0)} | {
        (m, n) for m in ("retrain", "fine_tune_last_layer", "reweight_recent") for n in (3, 7)}  # fmt: skip
    assert seen == {(w, m, n) for w in ("real", "simulated") for m, n in methods}
    first = out.groupby(["method", "days"])["window_date"].min()
    assert first["none", 0] == pd.Timestamp("2025-11-03") and out["window_date"].max() == pd.Timestamp("2025-12-22")
    for n in (3, 7):  # in use only once the last new day was published everywhere, before the first issue time
        assert first["retrain", n] == pd.Timestamp("2025-11-02") + pd.Timedelta(days=n + USABLE_AFTER)
        published = pd.Timestamp("2025-11-03") + pd.Timedelta(days=n, hours=max(r.lag_hours for r in REGIONS.values()))
        assert published <= first["retrain", n] - pd.Timedelta(hours=ISSUE_LEAD_HOURS)

    pred = predictions.read(private_mlflow / "p" / f"{out['run_id'].iloc[0]}.parquet")
    assert set(pred["adapt_method"]) == {m for m, _ in methods}
    simulated = pred["scenario"].str.startswith("simulated:")
    assert set(pred.loc[~simulated, "scenario"]) == {"real"} and simulated.mean() == 0.5
    # The simulated BC day starts an hour earlier in real time. Ontario's doesn't.
    starts = pred[pred["step"] == 0].groupby([simulated, "region"])["target_start_utc"].min().dt.hour
    assert (starts[False, "BC"], starts[True, "BC"]) == (8, 7) and starts[False, "ON_EX_NW"] == starts[True, "ON_EX_NW"]

    def mean(world, method, region):
        d = out[(out["world"] == world) & (out["method"] == method) & (out["region"] == region)]
        return d["mape"].mean()

    assert mean("real", "none", "ON_EX_NW") == pytest.approx(mean("simulated", "none", "ON_EX_NW"))
    assert mean("real", "shift_clock", "BC") == pytest.approx(mean("real", "none", "BC"))
    assert mean("simulated", "shift_clock", "BC") != pytest.approx(mean("simulated", "none", "BC"))

    year = drift_year(TinyNet, data, 2025, train_start=date(2023, 1, 1))
    both = year.pivot(index=["region", "window_date"], columns="world", values="mape").loc["BC"]
    same = np.isclose(both["real"], both["simulated"])
    assert same[both.index < "2025-11-02"].all() and not same[both.index > "2025-11-02"].any()


def test_the_seal_holds(data, private_mlflow):
    with pytest.raises((SealedError, ValueError)):
        repair_year(TinyNet, data, 2026, train_start=date(2024, 1, 1))
    with pytest.raises((SealedError, ValueError)):
        drift_year(TinyNet, data, 2026, train_start=date(2024, 1, 1))
