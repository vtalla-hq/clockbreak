"""SIMULATED repair experiment, and the drift alarm, on past winters. Writes the numbers behind docs/RESULTS_ADAPT.md.

    uv run python -m adapt.experiment repair --model baselines.gbm:LightGBMForecaster --years 2014-2025
    uv run python -m adapt.experiment drift  --model baselines.gbm:LightGBMForecaster --years 2010-2025

Repair, for each year: train one model as the harness would for nov-YYYY. Then live through two versions of that
winter, the real one and one where BC and Alberta skipped the fall-back (SIMULATED). Repair with the first 3, 7, 14
or 28 days after the change. Each repair forecasts from the first day it could have been in use, up to 22 December.
The real winter shows what a repair gains when nothing broke, so that can be taken off.

2026 is the real change, so it has one version only. It needs --unseal, which is the owner's decision only.
"""

import argparse
import json
from collections.abc import Callable
from contextlib import nullcontext
from datetime import date, timedelta
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from clockbreak import config, evaluate, metrics, predictions
from clockbreak.data import Demand, load_demand
from clockbreak.leakage import check_forecaster
from clockbreak.windows import build_windows

from . import drift, repair, simulate
from .jump import parse_years

CHANGED = ("BC", "AB")
OLD_RULE = {"BC": "America/Los_Angeles", "AB": "America/Denver"}  # neighbours that still fell back in 2026
USABLE_AFTER = 4  # a repair with n days is in use from day n + 4: BC's day n is published as day n + 3 begins
COMMON_START = max(repair.DAYS) + USABLE_AFTER  # from here every repair can be compared on the same days
NEXT_DAYS = 14
LAST_SCORED = (12, 22)  # stop before Christmas, which would swamp a one-hour effect
OUT = evaluate.ROOT / "data" / "adapt"  # not committed


def _daily(scored: pd.DataFrame, **labels) -> pd.DataFrame:
    return scored.groupby(["region", "window_date"])["ape"].mean().rename("mape").reset_index().assign(**labels)


def _start(model, name: str, first: date, last: date, change: date, data: Demand):
    if last >= config.SEAL_DATE and not data.unsealed:
        raise evaluate.SealedError(f"{name} would use demand from {config.SEAL_DATE} on")
    return evaluate._start_run(model, evaluate.Period(name, first, None, first, last, change), data)


def repair_year(
    make_model: Callable,
    data: Demand,
    year: int,
    methods=repair.METHODS,
    days=repair.DAYS,
    train_start: date = config.TRAIN_START,
    pred_dir: Path = evaluate.ROOT / "data" / "predictions",
    real_only: bool = False,
):
    """Daily MAPE per world, method, days of new data and region. `real_only` leaves the simulated version out."""
    period = evaluate.get_period(f"nov-{year}", data)
    change = period.change
    first, last = change + timedelta(days=1), date(year, *LAST_SCORED)
    base = make_model()
    inputs = {"feature_set": base.feature_set, "weather": base.weather}
    out, files = [], []
    really_changed = change >= config.SEAL_DATE
    worlds = [("real", data, {}, OLD_RULE if really_changed else None, "real")]
    if not (real_only or really_changed):
        sim = simulate.skip_fall_back(data, change, CHANGED)
        worlds.append(("simulated", sim.data, sim.zones, sim.old_rule, sim.scenario))
    with _start(base, f"repair-{year}", first, last, change, data) as run:
        mlflow.set_tag("simulated", worlds[-1][-1] if len(worlds) > 1 else "no")
        mlflow.log_params({"model": base.name, "seed": base.seed, "change": change, **inputs,
                           "train_start": train_start, "scored_first": first, "scored_last": last})  # fmt: skip
        fitted = False
        for world, demand, zones, old_rule, scenario in worlds:
            with simulate.clocks(zones) if zones else nullcontext():
                target = build_windows(demand, first, last, **inputs)
                past = build_windows(demand, train_start, change + timedelta(days=max(days)), **inputs).complete()
                day = past.rows["window_date"]
                old, new = day <= pd.Timestamp(period.train_end), day > pd.Timestamp(change)
                tune = past.subset((day >= pd.Timestamp(period.tune[0])) & (day <= pd.Timestamp(period.tune[1])))
                if not fitted:  # both worlds are the same until the change, so they share the old model
                    base.fit(past.subset(old), tune)
                    check_forecaster(base, demand, target)
                    fitted = True
                for method in methods:
                    for n in days if method in repair.NEEDS_DATA else (0,):
                        recent = new & (day <= pd.Timestamp(change + timedelta(days=n)))
                        windows = past.subset(old | recent)
                        is_new = (windows.rows["window_date"] > pd.Timestamp(change)).to_numpy()
                        try:
                            # Nested runs keep each fit's own settings apart.
                            with mlflow.start_run(nested=True, run_name=f"{world} {method} {n}d"):
                                done = repair.repair(method, base, make_model, windows, tune, is_new)
                        except repair.NotApplicable:
                            break
                        w, start = target, change + timedelta(days=n + USABLE_AFTER if n else 1)
                        if done.old_clock and old_rule:  # in an ordinary real winter the old rule is the real clock
                            w = build_windows(demand, first, last, feature_tz=old_rule, **inputs)
                        w = w.subset(w.rows["window_date"] >= pd.Timestamp(start))
                        pred = predictions.predict(done.model, w, demand, run.info.run_id, scenario, method, n)
                        files.append(pred)
                        scored = metrics.score_rows(pred, demand)
                        labels = {"world": world, "method": method, "days": n, "year": year, "run_id": run.info.run_id}
                        out.append(_daily(scored, model=base.name, feature_set=base.feature_set, **labels))
                        for name, s in scored.groupby("region"):
                            mlflow.log_metric(f"{world}.{method}.{n}d.{name}.mape", s["ape"].mean())
        path = predictions.write(pd.concat(files, ignore_index=True), pred_dir / f"{run.info.run_id}.parquet")
        mlflow.log_artifact(path)
    return pd.concat(out, ignore_index=True)


def _draw_rows(years: np.ndarray, draws: int, seed: int = 0):
    """Row numbers for each bootstrap draw: pick years with replacement, then 7-day blocks inside each.

    Winters differ far more than weeks do, so resampling only days would make the ranges too narrow.
    """
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(years == y) for y in np.unique(years)]
    for _ in range(draws):
        rows = []
        for k in rng.integers(0, len(groups), len(groups)):
            g, b = groups[k], metrics.BLOCK_DAYS
            starts = rng.integers(0, len(g), int(np.ceil(len(g) / b)))
            rows.append(g[(starts[:, None] + np.arange(b)).ravel()[: len(g)] % len(g)])
        yield np.concatenate(rows)


def recovery_table(daily: pd.DataFrame, first=COMMON_START, last=None, days=None, draws=metrics.DRAWS) -> pd.DataFrame:
    """Error recovered on days `first` to `last` after the change, all years pooled, by every repair or only those
    with `days` of new data. Give it one model and feature set.

    damage    what the simulated change cost the untouched model: its MAPE there minus in the real winter
    gain      how much a repair lowers MAPE in the simulated winter
    net       gain minus the same repair's gain in the real winter, which has nothing to do with the clock
    recovered net / damage in percent. Blank when damage isn't clearly above zero: a share of nothing means nothing
    """
    change = pd.to_datetime(daily["year"].map({y: evaluate.november_change(y) for y in daily["year"].unique()}))
    age = (pd.to_datetime(daily["window_date"]) - change).dt.days
    keep = (age >= first) & (age <= (last or 999))
    if days is not None:
        keep &= daily["days"].isin([0, days])
    out = []
    for region, d in daily[keep].groupby("region"):
        wide = d.pivot(index=["year", "window_date"], columns=["world", "method", "days"], values="mape").dropna()
        values, columns = wide.to_numpy(), list(wide.columns)
        rows = _draw_rows(wide.index.get_level_values("year").to_numpy(), draws)
        means = np.vstack([values.mean(0), [values[r].mean(0) for r in rows]])  # row 0 is the estimate
        at = {c: means[:, i] for i, c in enumerate(columns)}
        damage = at["simulated", "none", 0] - at["real", "none", 0]
        damage_limits = metrics.interval(damage[1:])
        for world, method, n in columns:
            if world != "simulated":
                continue
            gain = at["simulated", "none", 0] - at["simulated", method, n]
            net = gain - (at["real", "none", 0] - at["real", method, n])
            row = {"region": region, "method": method, "days": n, "years": wide.index.get_level_values(0).nunique()}
            with np.errstate(divide="ignore", invalid="ignore"):
                share = 100 * net / damage if damage_limits[0] > 0 else np.full_like(net, np.nan)
            for name, v in {"mape": at["simulated", method, n], "damage": damage, "gain": gain, "net": net,
                            "recovered": share}.items():  # fmt: skip
                row[name] = v[0]
                row[f"{name}_lo"], row[f"{name}_hi"] = (
                    (np.nan, np.nan) if np.isnan(v).all() else metrics.interval(v[1:])
                )
            out.append(row)
    return pd.DataFrame(out)


def right_away_table(daily: pd.DataFrame, draws=metrics.DRAWS) -> pd.DataFrame:
    """The same, on the 14 days after each repair could go into use. Rows for different `days` cover different days."""
    parts = []
    for n in sorted(set(daily["days"]) - {0}):
        first = n + USABLE_AFTER
        t = recovery_table(daily, first, first + NEXT_DAYS - 1, n, draws)
        parts.append(t.assign(new_days=n, scored=f"{first}-{first + NEXT_DAYS - 1}"))
    return pd.concat(parts, ignore_index=True)


def damage_by_age(daily: pd.DataFrame, draws=metrics.DRAWS) -> pd.DataFrame:
    """What the simulated change costs an untouched model, by days since the change. Takes drift_year's output."""
    d = daily.assign(method="none", days=0)
    spans = ((1, 3), (4, 7), (8, 14), (15, 28), (29, 45))
    return pd.concat(
        [recovery_table(d, a, b, draws=draws).assign(span=f"{a}-{b}") for a, b in spans], ignore_index=True
    )


def drift_year(make_model: Callable, data: Demand, year: int, train_start: date = config.TRAIN_START) -> pd.DataFrame:
    """Daily MAPE over a whole year from a model that never saw it, in the real and the SIMULATED version."""
    model = make_model()
    inputs = {"feature_set": model.feature_set, "weather": model.weather}
    change, first, last = evaluate.november_change(year), date(year, 1, 1), date(year, 12, 31)
    sim, out = simulate.skip_fall_back(data, change, CHANGED), []
    with _start(model, f"drift-{year}", first, last, change, data) as run:
        mlflow.set_tag("simulated", sim.scenario)
        target = build_windows(data, first, last, **inputs)
        known = target.rows["issue_utc"].min()
        past = build_windows(data, train_start, date(year - 1, 12, 31), published_by=known, **inputs).complete()
        is_tune = past.rows["window_date"] >= pd.Timestamp(year - 1, 1, 1)
        mlflow.log_params({"model": model.name, "seed": model.seed, **inputs, "train_windows": int((~is_tune).sum())})
        model.fit(past.subset(~is_tune), past.subset(is_tune))
        check_forecaster(model, data, target)

        def score(windows, demand, scenario):
            return metrics.score_rows(predictions.predict(model, windows, demand, run.info.run_id, scenario), demand)

        labels = {"year": year, "model": model.name, "feature_set": model.feature_set, "run_id": run.info.run_id}
        real = _daily(score(target, data, "real"), world="real", **labels)
        with simulate.clocks(sim.zones):
            after = build_windows(sim.data, change, last, **inputs)
            changed = _daily(score(after, sim.data, sim.scenario), world="simulated", **labels)
        before = real[real["window_date"] < pd.Timestamp(change)].assign(world="simulated")
        out = pd.concat([real, before, changed], ignore_index=True)
        mlflow.log_metrics(
            {f"{w}.{r}.mape": v for (w, r), v in out.groupby(["world", "region"])["mape"].mean().items()}
        )
    return out


def drift_table(daily: pd.DataFrame, min_earlier: int = 3) -> pd.DataFrame:
    """One row per judged year and region. The threshold comes from the real versions of earlier years only."""
    z = {}
    for (world, year), d in daily.groupby(["world", "year"]):
        table = drift.daily_z(d.rename(columns={"mape": "ape"}))
        for region in table:
            z[world, year, region] = table[region]
    years, regions, out = sorted(daily["year"].unique()), sorted(daily["region"].unique()), []
    for year in years[min_earlier:]:
        threshold = drift.calibrate([z["real", y, r] for y in years if y < year for r in regions])
        change = evaluate.november_change(year)
        for region in regions:
            real = z["real", year, region]
            out.append({
                "year": year, "region": region, "threshold": threshold, "watched_days": int(real.notna().sum()),
                "false_alarms": len(drift.alarms(real, threshold)),
                "delay_simulated": drift.detection_delay(z["simulated", year, region], change, threshold, region),
                "delay_real": drift.detection_delay(real, change, threshold, region),
            })  # fmt: skip
    return pd.DataFrame(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["repair", "drift"])
    p.add_argument("--model", required=True, help="module:Class of a Forecaster")
    p.add_argument("--settings", type=json.loads, default={}, help="JSON passed to the model's constructor")
    p.add_argument("--feature-set", choices=["clock", "clock_sun"], default="clock")
    p.add_argument("--years", type=parse_years, required=True)
    p.add_argument("--train-years", type=int, help="use at most this many years of training data; default all")
    p.add_argument("--real-only", action="store_true", help="repair: leave out the simulated version of each winter")
    p.add_argument("--unseal", action="store_true", help="read demand from 1 Nov 2026 on; the owner's decision only")
    a = p.parse_args(argv)
    if a.unseal and (a.what != "repair" or a.years != [2026]):
        p.error("--unseal is only for `repair --years 2026`")
    data = load_demand(unseal=a.unseal)

    def make_model():
        return evaluate.load_model(a.model, feature_set=a.feature_set, **a.settings)

    name = f"{a.what}-{make_model().name}-{a.feature_set}"
    if a.real_only or a.unseal:
        name = f"real-{name}"  # read by adapt.real_change, not by adapt.report
    for year in a.years:
        path = OUT / name / f"{year}.csv"
        if path.exists():
            print(f"{path} exists, skipped", flush=True)
            continue
        start = max(config.TRAIN_START, date(year - a.train_years, 1, 1)) if a.train_years else config.TRAIN_START
        if a.what == "repair":
            daily = repair_year(make_model, data, year, train_start=start, real_only=a.real_only)
        else:
            daily = drift_year(make_model, data, year, train_start=start)
        path.parent.mkdir(parents=True, exist_ok=True)
        daily.to_csv(path, index=False)
        print(f"{name} {year} done", flush=True)


if __name__ == "__main__":
    main()
