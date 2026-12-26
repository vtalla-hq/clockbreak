"""The daily job.

    uv run python -m api.daily forecast --record data/record     # evening before, 01:00 to 04:00 UTC
    uv run python -m api.daily score --record data/record        # any time; scores what has been published
    uv run python -m api.daily compare --record data/record --period nov-2025   # the before/after chart

SEALED: on real data this refuses until the owner passes --unseal (docs/CONTRACT.md). infra/daily.sh passes it when
infra/live.env says so.
"""

import argparse
import io
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import mlflow
import pandas as pd

from clockbreak import config, metrics, predictions
from clockbreak.data import Demand, load_demand
from clockbreak.evaluate import ROOT, Period, SealedError, _start_run, evaluate, get_period, load_model
from clockbreak.leakage import check_forecaster
from clockbreak.windows import build_windows

from . import record as rec

HOUR = pd.Timedelta(hours=1)
FIRST_REGION_TZ = "America/Toronto"  # its day starts before the others'
WAIT_FOR_GAPS = pd.Timedelta(days=7)
MODELS = ["baselines.naive:SameHourLastWeek", "baselines.naive:SameHourYesterday"]


class TimingError(RuntimeError):
    pass


def check_seal(data: Demand) -> None:
    if data.label != "synthetic" and not data.unsealed:
        raise SealedError(
            f"The live job needs demand from {config.SEAL_DATE} on. It stays sealed until the owner has run "
            "Project A's main regression; then set CLOCKBREAK_UNSEAL=yes in infra/live.env."
        )


def published(data: Demand, moment: pd.Timestamp) -> Demand:
    """Only demand that the lags in config.py say was out by `moment`."""
    load = {n: s[s.index + (1 + config.REGIONS[n].lag_hours) * HOUR <= moment] for n, s in data.load.items()}
    return replace(data, load=load)


def _models(specs, feature_set: str, data: Demand, issue: pd.Timestamp):
    """`module:Class` is trained on the contract's fixed periods; `module:Class=folder` is loaded instead."""
    past = None
    for spec in specs:
        spec, _, folder = spec.partition("=")
        model = load_model(spec, feature_set=feature_set)
        if folder:
            model = type(model).load(Path(folder))
        else:
            past = past or [
                build_windows(data, *days, feature_set=feature_set, published_by=issue).complete()
                for days in ((config.TRAIN_START, config.TRAIN_END), (config.TUNE_START, config.TUNE_END))
            ]
            model.fit(*past)
        yield model


def forecast(record: Path, data: Demand, specs=MODELS, day=None, feature_set: str = "clock") -> str:
    """Forecast `day` (default: Ontario's tomorrow) and commit it. The first model is the headline."""
    check_seal(data)
    record = rec.open_record(record)
    started = rec.now()
    day = pd.Timestamp(day or started.tz_convert(FIRST_REGION_TZ).date() + pd.Timedelta(days=1))
    path = f"forecasts/{day.date()}.parquet"
    if (record / path).exists():
        raise FileExistsError(f"{path} is already in the record; it is never overwritten")
    for old in sorted((record / "forecasts").glob("*.parquet"))[-1:]:
        if (label := predictions.read(old)["data_label"].iloc[0]) != data.label:
            raise ValueError(f"this record holds {label} forecasts; keep {data.label} ones elsewhere")

    data = published(data, started)
    rows = build_windows(data, day, day).rows
    opens, closes = rows["issue_utc"].max(), rows["window_start_utc"].min()
    if started >= closes:
        raise TimingError(f"{day.date()} began at {closes}; a forecast made now would be backdated")
    if started < opens:
        raise TimingError(f"too early for {day.date()}: its inputs are fixed at {opens}")

    parts = []
    for model in _models(specs, feature_set, data, rows["issue_utc"].min()):
        windows = build_windows(data, day, day, feature_set=model.feature_set, weather=model.weather)
        if model.weather != "none":
            raise ValueError(f"{model.name} uses weather that really happened, which nobody has in advance")
        with _start_run(model, Period("live", config.TRAIN_END, None, day.date(), day.date()), data) as run:
            mlflow.log_params({"model": model.name, "feature_set": model.feature_set, "window_date": day.date()})
            check_forecaster(model, data, windows)
            parts.append(predictions.predict(model, windows, data, run.info.run_id))
    df = predictions.validate(pd.concat(parts, ignore_index=True))
    if rec.now() >= closes or not predictions.published_ahead(df).all():
        raise TimingError(f"{day.date()} began while the forecast was being made; nothing was written")
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    rec.add(record, {path: buffer.getvalue()}, f"Forecast {day.date()} ({data.label} data)")
    return path


def _score_region(pred: pd.DataFrame, data: Demand, moment: pd.Timestamp) -> dict | None:
    """None while the day isn't fully published. After a week, a day with gaps is scored on the hours there are."""
    region = pred["region"].iloc[0]
    end = pred["target_start_utc"].max() + (1 + config.REGIONS[region].lag_hours) * HOUR
    scored = metrics.score_rows(pred, data)
    models = list(dict.fromkeys(pred["model"]))
    wanted = int((~((pred["step"] == 23) & (pred["local_hour"] == 0))).sum())
    if moment < end or scored.empty or (len(scored) < wanted and moment < end + WAIT_FOR_GAPS):
        return None
    by_model = {
        name: {
            "run_id": s["run_id"].iloc[0], "mape": s["ape"].mean(), "mae_mw": s["ae"].mean(), "hours": len(s),
        }
        for name, s in ((m, scored[scored["model"] == m]) for m in models)
    }  # fmt: skip
    top = scored[scored["model"] == models[0]].sort_values("step")
    hours = [
        {"local_hour": int(r.local_hour), "target_start_utc": r.target_start_utc.isoformat(),
         "y_pred_mw": round(r.y_pred_mw, 1), "y_mw": round(r.y_mw, 1)}
        for r in top.itertuples()
    ]  # fmt: skip
    return {"headline_model": models[0], "models": by_model, "by_hour": hours}


def score(record: Path, data: Demand) -> list[str]:
    """Score every valid forecast whose day has been published and that has no score yet."""
    check_seal(data)
    moment, files = rec.now(), {}
    data = published(data, moment)
    for path, proof in rec.verify(record).items():
        if not path.startswith("forecasts/"):
            continue
        if proof.problem:
            print(f"not scored: {path}: {proof.problem}")
            continue
        df = predictions.read(record / path)
        if df["data_label"].iloc[0] != data.label:
            raise ValueError(f"{path} was made from other data than {data.label}")
        for region, pred in df.groupby("region"):
            target = f"scores/{Path(path).stem}/{region}.json"
            if (record / target).exists() or (result := _score_region(pred, data, moment)) is None:
                continue
            body = {
                "window_date": Path(path).stem, "region": region, "data_label": data.label,
                "data_version": data.version, "scored_at": moment.isoformat(), "forecast_commit": proof.commit,
                "forecast_committed_at": proof.committed_at.isoformat(),
                "forecast_created_at": pred["created_at"].max().isoformat(), **result,
            }  # fmt: skip
            files[target] = _json(body)
    if files:
        rec.add(record, files, f"Score {len(files)} region days ({data.label} data)")
    return list(files)


def _json(body) -> bytes:
    return (json.dumps(body, indent=1, allow_nan=False) + "\n").encode()


def compare(record: Path, data: Demand, period_name: str, spec: str = MODELS[0], feature_set: str = "clock") -> str:
    """Backtest one November and save error before and after the change. evaluate() refuses sealed periods."""
    record, period = rec.open_record(record), get_period(period_name, data)
    if period.change is None:
        raise ValueError(f"{period_name} has no before and after")
    with tempfile.TemporaryDirectory() as tmp:
        run_id, result = evaluate(load_model(spec, feature_set=feature_set), data, period_name, Path(tmp))
        scored = metrics.score_rows(predictions.read(Path(tmp) / f"{run_id}.parquet"), data)
    change = pd.Timestamp(period.change)
    sides = [metrics.by_hour(scored[keep]) for keep in (scored["window_date"] < change, scored["window_date"] > change)]
    regions = []
    for name in config.REGIONS:
        before, after = (s[s["region"] == name].set_index("local_hour")["mape"] for s in sides)
        row = {k: result[f"{name}.{k}"] for k in ("mape_before", "mape_after", "jump", "jump_lo", "jump_hi")}
        if name != "ON_EX_NW":
            row |= {k: result[f"{name}.{k}"] for k in _MINUS}
        hours = [{"local_hour": int(h), "before": before[h], "after": after[h]} for h in before.index]
        regions.append({"region": name, **row, "by_hour": hours})
    body = {
        "period": period_name, "change": str(period.change), "first_day": str(period.first_day),
        "last_day": str(period.last_day), "model": scored["model"].iloc[0], "feature_set": feature_set,
        "run_id": run_id, "data_label": data.label, "data_version": data.version, "regions": regions,
    }  # fmt: skip
    path = f"comparisons/{period_name}.json"
    rec.add(record, {path: _json(body)}, f"Compare before and after, {period_name} ({data.label} data)", replace=True)
    return path


_MINUS = ("jump_minus_ontario", "jump_minus_ontario_lo", "jump_minus_ontario_hi")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job", choices=["forecast", "score", "compare"])
    p.add_argument("--record", type=Path, default=ROOT / "data" / "record")
    p.add_argument("--model", action="append", help="module:Class, or module:Class=folder to load a saved one")
    p.add_argument("--feature-set", choices=["clock", "clock_sun"], default="clock")
    p.add_argument("--day", help="forecast only: a day that hasn't started; default tomorrow")
    p.add_argument("--period", default="nov-2025", help="compare only")
    p.add_argument("--unseal", action="store_true", help="read demand from 1 Nov 2026 on; the owner's decision only")
    a = p.parse_args(argv)
    data, specs = load_demand(unseal=a.unseal), a.model or MODELS
    if a.job == "forecast":
        print("committed", forecast(a.record, data, specs, a.day, a.feature_set))
    elif a.job == "score":
        print("scored", score(a.record, data) or "nothing new")
    else:
        print("committed", compare(a.record, data, a.period, specs[0], a.feature_set))


if __name__ == "__main__":
    main()
