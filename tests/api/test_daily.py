import json
from dataclasses import replace

import mlflow
import numpy as np
import pandas as pd
import pytest

from api import daily, record
from api.demo import at
from clockbreak import predictions
from clockbreak.config import REGIONS
from clockbreak.evaluate import SealedError

DAY = "2026-12-10"
EVENING = pd.Timestamp(f"{DAY} 01:17", tz="UTC")  # still 9 December everywhere in Canada
FILE = f"forecasts/{DAY}.parquet"


def test_forecast_is_committed_before_the_day_starts(one_forecast):
    df = predictions.read(one_forecast / FILE)
    assert predictions.published_ahead(df).all()
    assert len(df) == 2 * 3 * 24 and set(df["data_label"]) == {"synthetic"}
    assert (df["created_at"] == EVENING).all()
    proof = record.verify(one_forecast)[FILE]
    assert proof.problem is None and proof.committed_at == EVENING < df["target_start_utc"].min()
    assert mlflow.get_run(df["run_id"].iloc[0]).data.params["window_date"].startswith(DAY)


def test_an_existing_forecast_is_never_overwritten(one_forecast, open_data):
    before = (one_forecast / FILE).read_bytes()
    with at(EVENING + pd.Timedelta(hours=1)), pytest.raises(FileExistsError):
        daily.forecast(one_forecast, open_data)
    assert (one_forecast / FILE).read_bytes() == before
    # Deleting it first doesn't help: git remembers.
    record.git(one_forecast, "rm", "-q", FILE)
    record.git(one_forecast, "commit", "-qm", "sneaky")
    with at(EVENING + pd.Timedelta(hours=1)), pytest.raises(FileExistsError):
        daily.forecast(one_forecast, open_data)


@pytest.mark.parametrize("hours, message", [(4, "backdated"), (30, "backdated"), (-1, "too early")])
def test_wrong_time_of_day_is_refused(rec_dir, open_data, hours, message):
    with at(EVENING + pd.Timedelta(hours=hours)), pytest.raises(daily.TimingError, match=message):
        daily.forecast(rec_dir, open_data, day=DAY)
    assert not (rec_dir / "forecasts").exists()


def test_a_run_that_crosses_midnight_writes_nothing(rec_dir, open_data, monkeypatch):
    times = iter([EVENING, EVENING + pd.Timedelta(hours=5)])
    monkeypatch.setattr(record, "now", lambda: next(times))
    with pytest.raises(daily.TimingError, match="while the forecast was being made"):
        daily.forecast(rec_dir, open_data)
    assert not (rec_dir / "forecasts").exists()


def test_real_data_is_refused_until_unsealed(rec_dir, data):
    real = replace(data, label="staged")  # SYNTHETIC values wearing the real label, seal on
    for job in (daily.forecast, daily.score):
        with at(EVENING), pytest.raises(SealedError, match="infra/live.env"):
            job(rec_dir, real)
    with pytest.raises(SealedError):
        daily.compare(rec_dir, real, "nov-2026")


def test_real_and_synthetic_forecasts_never_share_a_record(one_forecast, open_data):
    with at(EVENING + pd.Timedelta(days=1)), pytest.raises(ValueError, match="synthetic"):
        daily.forecast(one_forecast, replace(open_data, label="staged"))


def test_scores_appear_only_once_demand_is_published(one_forecast, open_data):
    seen = {}
    for days in range(1, 5):
        with at(EVENING + pd.Timedelta(days=days)):
            seen[days] = {p.split("/")[-1][:-5] for p in daily.score(one_forecast, open_data)}
    # The day ends around 07:00 UTC on 11 December; then come lags of 2, 24 and 48 hours.
    assert seen == {1: set(), 2: {"AB"}, 3: {"ON_EX_NW"}, 4: {"BC"}}

    s = json.loads((one_forecast / f"scores/{DAY}/AB.json").read_text())
    hours = pd.date_range(DAY, periods=24, freq="h", tz=REGIONS["AB"].tz).tz_convert("UTC")
    y = open_data.load["AB"]
    want = np.mean(np.abs(y[hours - pd.Timedelta(days=7)].to_numpy() / y[hours].to_numpy() - 1)) * 100
    assert s["models"]["same-hour-last-week"]["mape"] == pytest.approx(want)
    assert s["models"].keys() == {"same-hour-last-week", "same-hour-yesterday"}
    assert s["forecast_commit"] == record.verify(one_forecast)[FILE].commit


def _commit(rec_dir, message, when):
    stamp = f"{int(when.timestamp())} +0000"
    record.git(rec_dir, "add", "-A")
    record.git(rec_dir, "commit", "-qm", message, GIT_AUTHOR_DATE=stamp, GIT_COMMITTER_DATE=stamp)


def test_editing_a_forecast_later_is_caught_and_not_scored(one_forecast, open_data):
    df = predictions.read(one_forecast / FILE)
    predictions.write(df.assign(y_pred_mw=df["y_pred_mw"] * 1.01), one_forecast / FILE)
    assert "differs" in record.verify(one_forecast)[FILE].problem
    _commit(one_forecast, "improve", EVENING)  # even with a flattering commit date
    assert "changed" in record.verify(one_forecast)[FILE].problem
    with at(EVENING + pd.Timedelta(days=5)):
        assert daily.score(one_forecast, open_data) == []


def test_a_late_commit_is_caught_although_created_at_looks_right(one_forecast, tmp_path):
    other = record.open_record(tmp_path / "late")
    (other / "forecasts").mkdir()
    (other / FILE).write_bytes((one_forecast / FILE).read_bytes())
    assert record.verify(other)[FILE].problem == "never committed"
    _commit(other, "late", EVENING + pd.Timedelta(days=1))
    assert record.verify(other)[FILE].problem == "committed after its day had started"


def test_a_forged_created_at_is_caught(one_forecast, tmp_path):
    df = predictions.read(one_forecast / FILE)
    other = record.open_record(tmp_path / "forged")
    for name, shift, problem in [("late", 24, "created after"), ("odd", 1, "later than the commit")]:
        folder = record.open_record(other / name)
        predictions.write(df.assign(created_at=EVENING + pd.Timedelta(hours=shift)), folder / FILE)
        _commit(folder, "x", EVENING)
        assert problem in record.verify(folder)[FILE].problem


def test_a_failed_commit_leaves_the_record_usable(rec_dir, monkeypatch):
    real_git = record.git

    def broken(folder, *args, **env):
        if args[0] == "commit":
            raise RuntimeError("disk full")
        return real_git(folder, *args, **env)

    monkeypatch.setattr(record, "git", broken)
    with pytest.raises(RuntimeError, match="disk full"):
        record.add(rec_dir, {"scores/x/BC.json": b"{}"}, "m")
    monkeypatch.setattr(record, "git", real_git)
    assert record.verify(rec_dir) == {}
    record.add(rec_dir, {"scores/x/BC.json": b"{}"}, "m")


def test_witness_wants_tomorrows_forecast(one_forecast):
    with at(EVENING + pd.Timedelta(hours=2)):
        assert record.main([str(one_forecast), "--expect-next-day"]) == 0
    with at(EVENING + pd.Timedelta(hours=5)):  # that day has begun; now the 11th is due
        assert record.main([str(one_forecast), "--expect-next-day"]) == 1


def test_comparison_has_every_region_and_matches_the_harness(rec_dir, data):
    path = daily.compare(rec_dir, data, "nov-2025")
    body = json.loads((rec_dir / path).read_text())
    assert [r["region"] for r in body["regions"]] == ["BC", "AB", "ON_EX_NW"]
    run = mlflow.get_run(body["run_id"]).data.metrics
    for r in body["regions"]:
        assert r["jump"] == pytest.approx(run[f"{r['region']}.jump"])
        assert len(r["by_hour"]) == 24
        assert np.mean([h["before"] for h in r["by_hour"]]) == pytest.approx(r["mape_before"])
