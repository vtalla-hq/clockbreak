from datetime import date

import mlflow
import numpy as np
import pandas as pd
import pytest

from baselines.naive import SameHourLastWeek, SameHourYesterday
from clockbreak import metrics, predictions
from clockbreak.data import load_demand
from clockbreak.evaluate import SealedError, evaluate, get_period, november_change
from clockbreak.windows import build_windows


def test_november_change_is_the_first_sunday():
    assert [november_change(y) for y in (2015, 2024, 2025, 2026)] == [
        date(2015, 11, 1), date(2024, 11, 3), date(2025, 11, 2), date(2026, 11, 1)]  # fmt: skip


def test_past_november_end_to_end(data, private_mlflow):
    run_id, result = evaluate(SameHourLastWeek(), data, "nov-2025", private_mlflow / "out")
    run = mlflow.get_run(run_id)
    assert run.data.tags["data_label"] == "synthetic"
    assert run.data.metrics["BC.mape"] == pytest.approx(result["BC.mape"])
    pred = predictions.read(private_mlflow / "out" / f"{run_id}.parquet")
    assert set(pred["run_id"]) == {run_id} and len(pred) == 3 * 57 * 24

    # Recompute one region's score straight from the series: same clock hour, seven days before.
    s = data.load["AB"]
    hours = pd.date_range("2025-10-05", "2025-12-01", freq="h", tz="America/Edmonton", inclusive="left")
    hours = hours[~((hours.date == date(2025, 11, 2)) & (hours.hour == 23))]  # hour 25 of the change day
    before = pd.DatetimeIndex([h - pd.DateOffset(days=7) for h in hours])
    y, p = s[hours.tz_convert("UTC")].to_numpy(), s[before.tz_convert("UTC")].to_numpy()
    assert result["AB.hours"] == len(hours)
    assert result["AB.mape"] == pytest.approx(np.mean(np.abs(p / y - 1)) * 100, rel=1e-3)
    assert result["AB.mape_lo"] < result["AB.mape"] < result["AB.mape_hi"]
    assert result["AB.jump_minus_ontario"] == pytest.approx(result["AB.jump"] - result["ON_EX_NW.jump"])


@pytest.mark.parametrize("period", ["test", "nov-2026"])
def test_sealed_periods_are_refused(data, private_mlflow, period):
    with pytest.raises(SealedError):
        evaluate(SameHourYesterday(), data, period, private_mlflow)


def test_unsealed_test_period_works_on_synthetic_data(staged, private_mlflow):
    run_id, result = evaluate(SameHourYesterday(), load_demand(staged, unseal=True), "test", private_mlflow)
    tags = mlflow.get_run(run_id).data.tags
    assert tags["unsealed"] == "True" and tags["data_label"] == "synthetic"
    assert result["BC.hours"] > 28 * 24


def test_tune_period_stays_before_the_seal(data):
    p = get_period("tune", data)
    assert (p.train_end, p.first_day, p.last_day) == (date(2025, 12, 31), date(2026, 1, 1), date(2026, 10, 31))


def _one_day(data):
    w = build_windows(data, "2025-06-10", "2025-06-10")
    return predictions.predict(SameHourLastWeek(), w, data, "r")


def test_prediction_file_rules(data):
    df = _one_day(data)
    assert not predictions.published_ahead(df).any()  # made now, for a day long past
    early = df.assign(created_at=pd.Timestamp("2025-06-09 23:00", tz="UTC"))
    assert predictions.published_ahead(early).all()
    with pytest.raises(ValueError, match="missing"):
        predictions.validate(df.assign(y_pred_mw=np.nan))
    with pytest.raises(ValueError, match="duplicate"):
        predictions.validate(pd.concat([df, df]))


def test_known_errors_give_known_scores(data):
    df = _one_day(data)
    truth = metrics.score_rows(df, data)["y_mw"].to_numpy()
    df = df.sort_values(["region", "step"]).assign(y_pred_mw=truth * 1.1)
    scored = metrics.score_rows(df, data)
    np.testing.assert_allclose(scored["ape"], 10)
    np.testing.assert_allclose(scored["ae"], truth * 0.1)


def test_spring_day_does_not_score_the_next_midnight(data):
    w = build_windows(data, "2025-03-09", "2025-03-10", regions=["ON_EX_NW"])
    scored = metrics.score_rows(predictions.predict(SameHourLastWeek(), w, data, "r"), data)
    assert scored.groupby("window_date").size().tolist() == [23, 24]
    assert not scored["target_start_utc"].duplicated().any()


def test_block_bootstrap_is_wider_for_related_days_and_covers_the_truth():
    days = pd.date_range("2025-01-01", periods=70)
    weekly = np.repeat(np.random.default_rng(1).normal(5, 1, 10), 7)  # every day in a week shares one error
    scored = pd.DataFrame({"window_date": days, "ape": weekly})

    def width(block):
        lo, hi = metrics.interval(metrics.bootstrap_means(scored, days, block_days=block))
        assert lo < weekly.mean() < hi
        return hi - lo

    assert width(7) > 1.5 * width(1)
