"""Judge the real change of 1 November 2026 by the rules in docs/decisions/06-judging-november-2026.md.

    python -m adapt.real_change --unseal

Reads finished MLflow runs and the files adapt.experiment saved. Writes docs/RESULTS_2026.md and
web/src/real-change.json. Only averages of forecast error leave here, never demand.
"""

import argparse
import json
from datetime import UTC, datetime, timedelta

import mlflow
import numpy as np
import pandas as pd

from baselines.report import INPUTS, LABEL, gpu, table, title
from baselines.run_models import NOVEMBERS, SPECS, defaults, find_runs, jobs, key
from clockbreak import metrics, predictions
from clockbreak.data import load_demand
from clockbreak.evaluate import ROOT, get_period, november_change

from .experiment import CHANGED, NEXT_DAYS, OUT, USABLE_AFTER
from .jump import ALL_HOURS, CONTROL, jump_table
from .report import LABELS

MAIN = [("lightgbm", "clock"), ("transformer", "clock"), ("scratch-net", "clock")]
REPAIRED = [("lightgbm", "clock"), ("lightgbm", "clock_sun"), ("scratch-net", "clock")]
YEAR = 2026
PAST = tuple(int(n[-4:]) for n in NOVEMBERS)
PLACE = ["region", "window_date", "step", "local_hour"]


def verdict(value: float, ordinary: list[float]) -> str:
    """The rule fixed before November 2026 was opened. Only a rise counts: the question is what got worse."""
    return "worse than in any ordinary November" if value > max(ordinary) else "within ordinary Novembers"


def average(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Percent error of each forecast hour, averaged over seeds or models that scored the same hours."""
    out = pd.concat([f[[*PLACE, "ape"]] for f in frames]).groupby(PLACE, as_index=False)["ape"].agg(["mean", "size"])
    if (out["size"] != len(frames)).any():
        raise ValueError("the runs being averaged did not score the same hours")
    return out.rename(columns={"mean": "ape"}).drop(columns="size")


def compare(scored: pd.DataFrame, year: int, days_after: int | None = None) -> pd.DataFrame:
    """jump_table for one November; `days_after` stops early, to look at the first days alone."""
    period = get_period(f"nov-{year}", None)
    last = period.change + timedelta(days=days_after) if days_after else period.last_day
    return jump_table(scored, period.change, period.first_day, last).set_index(["region", "local_hour"])


def sides(scored: pd.DataFrame, year: int) -> pd.DataFrame:
    """Mean error before and after the change by region, for models shown without a range."""
    change = pd.Timestamp(november_change(year))
    before, after = (scored[m].groupby("region")["ape"].mean() for m in
                     (scored["window_date"] < change, scored["window_date"] > change))  # fmt: skip
    return pd.DataFrame({"before": before, "after": after})


def gains(daily: pd.DataFrame) -> pd.DataFrame:
    """Points of MAPE each repair gained over doing nothing in the 14 days after it could go into use."""
    daily = daily[daily["world"] == "real"]
    if daily.duplicated(["year", "region", "window_date", "method", "days"]).any():
        raise ValueError("a winter was scored twice; delete one of the files")
    change = pd.to_datetime(daily["year"].map({y: november_change(y) for y in daily["year"].unique()}))
    daily = daily.assign(age=(pd.to_datetime(daily["window_date"]) - change).dt.days)
    untouched = daily[daily["method"] == "none"].set_index(["year", "region", "age"])["mape"].sort_index()
    out = []
    for n in sorted(set(daily["days"]) - {0}):
        ages = pd.RangeIndex(n + USABLE_AFTER, n + USABLE_AFTER + NEXT_DAYS)
        part = daily[daily["age"].isin(ages) & (daily["method"] != "none") & daily["days"].isin([0, n])]
        for (year, region, method), d in part.groupby(["year", "region", "method"]):
            gain = (untouched[year, region].reindex(ages) - d.set_index("age")["mape"].reindex(ages)).to_numpy()
            if np.isnan(gain).any():
                raise ValueError(f"{year} {region} {method} {n}: a day has no score")
            as_rows = pd.DataFrame({"window_date": pd.date_range("2000-01-01", periods=len(gain)), "ape": gain})
            lo, hi = metrics.interval(metrics.bootstrap_means(as_rows, pd.DatetimeIndex(as_rows["window_date"])))
            row = {"year": year, "region": region, "method": method, "days": n}
            out.append(row | {"gain": gain.mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(out)


def one_setting(name: str, daily: pd.DataFrame) -> None:
    """Winters repaired with different settings, seeds or years of training can't be compared."""
    runs = {y: mlflow.get_run(i).data.params for y, i in daily.groupby("year")["run_id"].first().items()}
    used = {(p["settings"], p["seed"]) for p in runs.values()}
    # The first winters were run before the start of training was logged; docs/RESULTS_ADAPT.md says five years.
    spans = {y - int(p["train_start"][:4]) if "train_start" in p else 5 for y, p in runs.items()}
    if len(used) != 1 or len(spans) != 1:
        raise SystemExit(f"{name}: the winters differ in settings, seed or training years: {used}, {spans}")


def repair_rows(model: str, feature_set: str) -> pd.DataFrame:
    """One row per region, repair and number of new days: 2026 next to the lowest and highest ordinary winter."""
    name = f"repair-{model}-{feature_set}"
    files = [f for folder in (OUT / name, OUT / f"real-{name}") for f in sorted(folder.glob("*.csv"))]
    have = sorted(int(f.stem) for f in files)
    if have != [*PAST, YEAR]:
        raise SystemExit(f"{name}: needs one file for each of {PAST[0]} to {YEAR}, found {have}")
    daily = pd.concat([pd.read_csv(f, parse_dates=["window_date"]) for f in files], ignore_index=True)
    one_setting(name, daily)
    return against_past(gains(daily)).assign(model=model, feature_set=feature_set)


def against_past(g: pd.DataFrame) -> pd.DataFrame:
    now, past = g[g["year"] == YEAR], g[g["year"].isin(PAST)]
    spread = past.groupby(["region", "method", "days"])["gain"].agg(["min", "max", "size"]).reset_index()
    out = now.drop(columns="year").merge(spread, on=["region", "method", "days"], how="outer")
    if out.isna().any(axis=None) or (out["size"] != len(PAST)).any():
        raise SystemExit("a repair is missing in some year")
    return out.assign(helped=(out["gain"] > out["max"]) & (out["method"] != "shift_clock"))


def signed(v) -> str:
    return f"{v:+.2f}"


def judge(scored: dict, repairs: pd.DataFrame) -> tuple[list[str], dict]:
    """The report's sections and the numbers for the web page.

    scored: ((model, inputs), year) -> that model's percent error by forecast hour, for every year in PAST and YEAR
    """
    years, regions = (*PAST, YEAR), (*CHANGED, CONTROL)
    order = list(dict.fromkeys(w for w, _ in scored))
    combined = {y: average([scored[w, y] for w in MAIN]) for y in years}
    whole = {y: compare(combined[y], y) for y in years}
    week = {y: compare(combined[y], y, 7) for y in years}
    each = {w: {y: sides(scored[w, y], y) for y in years} for w in order}

    def beyond(tables, region, hour=ALL_HOURS):
        return {y: float(t.loc[(region, hour), "jump_minus_ontario"]) for y, t in tables.items()}

    def against(values):
        old = [values[y] for y in PAST]
        rank = 1 + sum(v > values[YEAR] for v in old)
        return [
            signed(values[YEAR]),
            f"{signed(min(old))} to {signed(max(old))}",
            f"{rank} of {len(years)}" + (" (tied)" if values[YEAR] in old else ""),
        ]

    def alone(w, region):
        rise = {y: t["after"] - t["before"] for y, t in each[w].items()}
        return {y: float(r[region] - r[CONTROL]) for y, r in rise.items()}

    main_values = {r: beyond(whole, r) for r in CHANGED}
    verdicts = {r: verdict(v[YEAR], [v[y] for y in PAST]) for r, v in main_values.items()}
    ranges = {r: whole[YEAR].loc[(r, ALL_HOURS), ["jump_minus_ontario_lo", "jump_minus_ontario_hi"]] for r in CHANGED}
    out = [
        "## 1. Did forecasts get worse?\n",
        "The three models trained here, told only the clock hour, averaged.\n",
        table(["Region", "Rise beyond Ontario, 2026", "Range", "Ten ordinary Novembers", "Rank, 1 = worst", "Verdict"],
              [[LABEL[r], against(v)[0], "[{:+.2f}, {:+.2f}]".format(*ranges[r]), *against(v)[1:], verdicts[r]]
               for r, v in main_values.items()]),
        "\"Within ordinary Novembers\" does not mean nothing broke: real damage smaller than the usual swing between "
        "years would look the same. \"Worse than in any\" is not proof either: with ten years to compare, chance alone "
        f"puts a region on top 1 time in {len(years)}. Model settings were chosen on January to October 2026, which "
        "includes the 28 days before the change, so 2026's rise may look slightly too big.\n",
        "Every year. The first three columns are plain rises, before taking off Ontario's.\n",
        table(["Year", *(LABEL[r] for r in regions), *(f"{LABEL[r]} beyond Ontario" for r in CHANGED)],
              [[y, *(signed(whole[y].loc[(r, ALL_HOURS), "jump"]) for r in regions),
                *(signed(main_values[r][y]) for r in CHANGED)] for y in years]),
        "### Side numbers, not used for the verdict\n",
        "Many are shown, so some will look unusual by chance.\n",
        "First 7 days after the change alone, rise beyond Ontario:\n",
        table(["Region", "2026", "Ten ordinary Novembers", "Rank, 1 = worst"],
              [[LABEL[r], *against(beyond(week, r))] for r in CHANGED]),
        "Each model alone, rise beyond Ontario:\n",
        table(["Model", "Inputs", "Region", "2026", "Ten ordinary Novembers", "Rank, 1 = worst"],
              [[*title(w), LABEL[r], *against(alone(w, r))] for w in order for r in CHANGED]),
        "Average error in the 28 days before and after, 2026:\n",
        table(["Model", "Inputs", *(LABEL[r] for r in regions)],
              [[*title(w), *("{:.2f} → {:.2f}".format(*each[w][YEAR].loc[r]) for r in regions)] for w in order]),
        "Each hour of the day, rise beyond Ontario, the three models averaged:\n",
        table(["Local hour", *(f"{LABEL[r]}: {what}" for r in CHANGED for what in ("2026", "ordinary", "rank"))],
              [[f"{h:02d}:00", *(c for r in CHANGED for c in against(beyond(whole, r, h)))] for h in range(24)]),
        "## 2. Which repair helped?\n",
        "Points of MAPE gained over doing nothing, in the 14 days after each repair could go into use. In brackets: "
        "the lowest and highest gain of the same repair in ten ordinary winters. Bold: above all ten.\n",
    ]  # fmt: skip
    for (model, inputs), part in repairs.groupby(["model", "feature_set"], sort=False):
        rows = []
        for r in regions:
            for m in [m for m in LABELS if m in set(part["method"])]:
                cells = part[(part["region"] == r) & (part["method"] == m)].sort_values("days")
                if m == "shift_clock":
                    texts = [f"{c.gain:+.2f}, range [{c.lo:+.2f}, {c.hi:+.2f}]" for c in cells.itertuples()]
                else:
                    texts = [("**{}**" if c.helped else "{}").format(signed(c.gain))
                             + f" ({c.min:+.2f} to {c.max:+.2f})" for c in cells.itertuples()]  # fmt: skip
                rows.append([LABEL[r], LABELS[m], *texts])
        days = [f"{n} days" for n in sorted(part["days"].unique())]
        out += [f"### {model}, {INPUTS[inputs]} inputs\n", table(["Region", "Repair", *days], rows)]
    tried = repairs[repairs["region"].isin(CHANGED) & (repairs["method"] != "shift_clock")]
    out += [
        f"In BC and Alberta {int(tried['helped'].sum())} of {len(tried)} cells are above all ten ordinary winters. "
        f"Chance alone would give about {len(tried) / len(years):.0f}, though neighbouring cells aren't independent.\n",
        "Shifting the clock input does nothing in an ordinary winter, or in Ontario, so it has a range instead. "
        "Fourteen days are only two blocks, so that range is very rough.\n",
        "### Percent of lost accuracy recovered\n",
    ]
    worse = [r for r in CHANGED if verdicts[r].startswith("worse")]
    if worse:
        lost = repairs[repairs["region"].isin(worse)]
        out += [
            "A repair's gain as a share of the region's main number in part 1. Rough: the days and models differ.\n",
            table(["Model", "Inputs", "Region", "Repair", "Days of new data", "Share"],
                  [[*title((c.model, c.feature_set)), LABEL[c.region], LABELS[c.method],
                    f"none, on the days used for {c.days}" if c.method == "shift_clock" else c.days,
                    f"{100 * c.gain / main_values[c.region][YEAR]:.0f}%"] for c in lost.itertuples()]),
        ]  # fmt: skip
    else:
        out.append("Not given: neither region was worse than in every ordinary November.\n")

    def rounded(v):  # six decimals: the page rounds to two, and rounding twice can move the last digit
        return round(float(v), 6)

    page = {
        "rises": [
            {"year": y, **{r: rounded(whole[y].loc[(r, ALL_HOURS), "jump"]) for r in regions},
             "beyond": {r: rounded(main_values[r][y]) for r in CHANGED}} for y in years
        ],
        "ranges": {r: [rounded(v) for v in ranges[r]] for r in CHANGED},
        "verdicts": verdicts,
        "models": [
            {"model": w[0], "inputs": title(w)[1], **{r: [rounded(v) for v in each[w][YEAR].loc[r]] for r in regions}}
            for w in order
        ],
        "tried": {"cells": len(tried), "helped": int(tried["helped"].sum())},  # LightGBM's sun runs count here only
        "repairs": [
            {"model": c.model, "region": c.region, "method": c.method, "days": int(c.days), "helped": bool(c.helped),
             **{k: rounded(getattr(c, k)) for k in ("gain", *(("lo", "hi") if c.method == "shift_clock"
                                                             else ("min", "max")))}}
            for c in repairs[repairs["feature_set"] == "clock"].itertuples()
        ],
    }  # fmt: skip
    return out, page


def collect(found: list) -> dict:
    """(model, inputs) -> year -> seed -> run. Every planned seed must be there: a mean over fewer isn't the plan."""
    runs = {}
    for r in found:  # newest first
        model, inputs, seed, period, settings = key(r)
        if period.startswith("nov-") and settings == defaults(model):
            runs.setdefault(((model, inputs), int(period[-4:])), {}).setdefault(seed, r)
    planned = [j for m in SPECS for stage in ("final", "change") for j in jobs(stage, m) if j[3] != "tune"]
    missing = [j[:4] for j in planned if j[2] not in runs.get(((j[0], j[1]), int(j[3][-4:])), {})]
    if missing:
        raise SystemExit(f"{len(missing)} planned runs are missing: {missing}")
    return {at: runs[at] for j in planned if (at := ((j[0], j[1]), int(j[3][-4:]))) in runs}  # models in SPECS order


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--unseal", action="store_true", required=True, help="the owner's decision only")
    p.parse_args(argv)
    sealed_version, data = load_demand().version, load_demand(unseal=True)
    runs = collect(find_runs(sealed_version, "final") + find_runs(data.version, "change"))

    def score(run):
        return metrics.score_rows(predictions.read(ROOT / "data" / "predictions" / f"{run.info.run_id}.parquet"), data)

    scored = {at: average([score(r) for r in seeds.values()]) for at, seeds in runs.items()}
    sections, page = judge(scored, pd.concat([repair_rows(*w) for w in REPAIRED], ignore_index=True))

    now = [(w, s, r) for (w, y), seeds in runs.items() if y == YEAR for s, r in sorted(seeds.items())]
    dates = sorted(datetime.fromtimestamp(r.info.start_time / 1000, UTC) for *_, r in now)
    commits = sorted({r.data.tags["git_commit"][:7] for *_, r in now})
    text = [
        "# Results: the real change of 1 November 2026\n",
        "Written by `python -m adapt.real_change --unseal`. Don't edit by hand. The rules were committed before "
        "November 2026 was opened: [decisions/06](decisions/06-judging-november-2026.md).\n",
        f"Real data, `data_version` {data.version} with November 2026 opened. Runs of {dates[0]:%Y-%m-%d} to "
        f"{dates[-1]:%Y-%m-%d} UTC on Windows 11, {gpu()}, from commits {', '.join(commits)}.\n",
        "```\n# with CLOCKBREAK_STAGED_DIR set, after `final` for every model (see RESULTS_MODELS.md)\n"
        "python -m baselines.run_models change --unseal --model <each model>\n"
        """S='{"learning_rate":0.1,"chunk":100,"max_chunks":4}'\n"""
        "for f in clock clock_sun; do  # 2016-2025: RESULTS_ADAPT.md\n"
        "  python -m adapt.experiment repair --unseal --years 2026 --train-years 5 --feature-set $f "
        """--model baselines.gbm:LightGBMForecaster --settings "$S"\ndone\n"""
        "N='--train-years 5 --model model.forecaster:ScratchForecaster'\n"
        "python -m adapt.experiment repair --real-only --years 2016-2025 $N\n"
        "python -m adapt.experiment repair --unseal --years 2026 $N\n"
        "python -m adapt.real_change --unseal\n```\n",
        "All numbers are points of MAPE. A rise is the 28 days after 1 November against the 28 before. "
        '"Beyond Ontario" takes off Ontario\'s rise. Ranges are 95%, from resampled weeks, and rough: 28 days is '
        "four blocks.\n",
        *sections,
        "## MLflow runs\n",
        table(["Model", "Inputs", "Seed", "Run"], [[*title(w), s, f"`{r.info.run_id}`"] for w, s, r in now]),
    ]
    (ROOT / "docs" / "RESULTS_2026.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    (ROOT / "web" / "src" / "real-change.json").write_text(json.dumps(page, indent=1) + "\n", "utf-8", newline="\n")
    print(json.dumps({k: page[k] for k in ("verdicts", "ranges")} | {"2026": page["rises"][-1]}, indent=1))


if __name__ == "__main__":
    main()
