"""Train one model, score one period, record it in MLflow.

    uv run python -m clockbreak.evaluate --model baselines.naive:SameHourYesterday --period nov-2025

Periods: tune (Jan to Oct 2026), nov-YYYY (28 days each side of that year's November clock change),
test (from 1 Nov 2026). test and nov-2026 are refused without --unseal.
"""

import argparse
import importlib
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import mlflow
import pandas as pd

from . import config, metrics, predictions
from .data import Demand, load_demand
from .leakage import check_forecaster
from .windows import build_windows

ROOT = Path(__file__).resolve().parents[2]
SIDE_DAYS = 28


class SealedError(RuntimeError):
    pass


@dataclass(frozen=True)
class Period:
    name: str
    train_end: date
    tune: tuple[date, date] | None
    first_day: date
    last_day: date
    change: date | None = None  # clock-change Sunday when the period compares before with after


def november_change(year: int) -> date:
    return date(year, 11, 1) + timedelta(days=(6 - date(year, 11, 1).weekday()) % 7)


def get_period(name: str, data: Demand) -> Period:
    if name == "tune":
        return Period(name, config.TRAIN_END, None, config.TUNE_START, config.TUNE_END)
    if name == "test":
        newest = max(s.index[-1].tz_convert(config.REGIONS[r].tz) for r, s in data.load.items()).date()
        return Period(name, config.TRAIN_END, (config.TUNE_START, config.TUNE_END), config.SEAL_DATE, newest)
    if m := re.fullmatch(r"nov-(20\d\d)", name):
        year = int(m[1])
        if year < 2007:
            raise ValueError("the clocks changed in October before 2007")
        change, side = november_change(year), timedelta(days=SIDE_DAYS)
        first = change - side
        tune = (date(year, 1, 1), first - timedelta(days=1))
        return Period(name, date(year - 1, 12, 31), tune, first, change + side, change)
    raise ValueError(f"unknown period {name!r}")


def summarise(scored: pd.DataFrame, period: Period) -> dict[str, float]:
    """Flat metric names. *_lo and *_hi are 95% block-bootstrap limits."""
    out: dict[str, float] = {}

    def put(key, value, draws):
        out[key] = float(value)
        out[f"{key}_lo"], out[f"{key}_hi"] = metrics.interval(draws)

    every_day = pd.date_range(period.first_day, period.last_day)
    jumps = {}
    for name, s in scored.groupby("region"):
        put(f"{name}.mape", s["ape"].mean(), metrics.bootstrap_means(s, every_day))
        put(f"{name}.mae_mw", s["ae"].mean(), metrics.bootstrap_means(s, every_day, "ae"))
        out[f"{name}.hours"] = len(s)
        if period.change:
            change = pd.Timestamp(period.change)  # the change day itself is left out, as in Project A
            sides = [every_day[every_day < change], every_day[every_day > change]]
            parts = [s[s["window_date"].isin(days)] for days in sides]
            means = [p["ape"].mean() for p in parts]
            draws = [metrics.bootstrap_means(p, d, seed=k) for k, (p, d) in enumerate(zip(parts, sides, strict=True))]
            out[f"{name}.mape_before"], out[f"{name}.mape_after"] = map(float, means)
            jumps[name] = means[1] - means[0], draws[1] - draws[0]
            put(f"{name}.jump", *jumps[name])
    for name in jumps.keys() - {"ON_EX_NW"}:
        if "ON_EX_NW" in jumps:
            put(f"{name}.jump_minus_ontario", *(a - b for a, b in zip(jumps[name], jumps["ON_EX_NW"], strict=True)))
    return out


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _start_run(model, period: Period, data: Demand):
    if "MLFLOW_TRACKING_URI" not in os.environ:
        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name("clockbreak") is None:
        local = "MLFLOW_TRACKING_URI" not in os.environ
        mlflow.create_experiment("clockbreak", (ROOT / "mlartifacts").as_uri() if local else None)
    mlflow.set_experiment("clockbreak")
    return mlflow.start_run(
        run_name=f"{model.name} {period.name}",
        tags={
            "data_label": data.label,
            "data_version": data.version,
            "unsealed": str(data.unsealed),
            "optimistic_weather": str(model.weather != "none"),
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": str(bool(_git("status", "--porcelain"))),
        },
    )


def evaluate(model, data: Demand, period_name: str, out_dir: Path = ROOT / "data" / "predictions"):
    """Returns (run_id, metrics dict). Fitting uses only demand published by the first forecast's issue time."""
    period = get_period(period_name, data)
    if max(period.first_day, period.last_day) >= config.SEAL_DATE and not data.unsealed:
        raise SealedError(
            f"{period_name} uses demand from {config.SEAL_DATE} on. It stays sealed until the owner has run "
            "Project A's main regression; then pass --unseal."
        )
    inputs = {"feature_set": model.feature_set, "weather": model.weather}
    scored_windows = build_windows(data, period.first_day, period.last_day, **inputs)
    known = scored_windows.rows["issue_utc"].min()
    train = build_windows(data, config.TRAIN_START, period.train_end, published_by=known, **inputs).complete()
    tune = period.tune and build_windows(data, *period.tune, published_by=known, **inputs).complete()
    if not len(train):
        raise ValueError(f"no complete training windows up to {period.train_end}")

    with _start_run(model, period, data) as run:
        mlflow.log_params(
            {
                "model": model.name, "seed": model.seed, "period": period.name, **inputs,
                "first_day": period.first_day, "last_day": period.last_day,
                "train_first": train.rows["window_date"].min().date(),
                "train_last": train.rows["window_date"].max().date(),
                "train_windows": len(train), "tune_windows": len(tune) if tune else 0,
                "issue_lead_hours": config.ISSUE_LEAD_HOURS,
                **{f"lag_hours_{k}": r.lag_hours for k, r in config.REGIONS.items()},
                "bootstrap": f"{metrics.DRAWS} draws, {metrics.BLOCK_DAYS}-day blocks",
            }
        )  # fmt: skip
        model.fit(train, tune)
        mlflow.log_param("leak_checked_windows", check_forecaster(model, data, scored_windows))
        pred = predictions.predict(model, scored_windows, data, run.info.run_id)
        scored = metrics.score_rows(pred, data)
        result = summarise(scored, period)
        mlflow.log_metrics(result)
        hourly = metrics.by_hour(scored)
        for r in hourly.itertuples():
            mlflow.log_metric(f"{r.region}.mape_by_hour", r.mape, step=r.local_hour)
            mlflow.log_metric(f"{r.region}.mae_mw_by_hour", r.mae, step=r.local_hour)
        mlflow.log_artifact(predictions.write(pred, out_dir / f"{run.info.run_id}.parquet"))
    return run.info.run_id, result


def load_model(spec: str, **kwargs):
    module, _, cls = spec.partition(":")
    return getattr(importlib.import_module(module), cls)(**kwargs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="module:Class of a Forecaster")
    p.add_argument("--period", required=True)
    p.add_argument("--data", choices=["staged", "synthetic"], default="staged")
    p.add_argument("--feature-set", choices=["clock", "clock_sun"], default="clock")
    p.add_argument("--weather", choices=["none", "actual_optimistic"], default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--unseal", action="store_true", help="read demand from 1 Nov 2026 on; the owner's decision only")
    a = p.parse_args(argv)

    if a.data == "synthetic":
        from .synthetic import write_synthetic

        with tempfile.TemporaryDirectory() as tmp:
            data = load_demand(write_synthetic(tmp), unseal=a.unseal)
    else:
        data = load_demand(unseal=a.unseal)
    model = load_model(a.model, feature_set=a.feature_set, weather=a.weather, seed=a.seed)
    run_id, result = evaluate(model, data, a.period)
    print(f"{model.name} | {a.period} | {data.label.upper()} data {data.version} | MLflow run {run_id}")
    if a.weather != "none":
        print("OPTIMISTIC: this model was given the weather that really happened")
    for key in sorted(k for k in result if not k.endswith(("_lo", "_hi"))):
        limits = f"  [{result[key + '_lo']:.2f}, {result[key + '_hi']:.2f}]" if key + "_lo" in result else ""
        print(f"  {key:32} {result[key]:10.2f}{limits}")


if __name__ == "__main__":
    main()
