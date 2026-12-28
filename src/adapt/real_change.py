"""Judge the real change of 1 November 2026 by the rules in docs/decisions/06-judging-november-2026.md.

    python -m adapt.real_change --unseal

Reads finished MLflow runs and the files adapt.experiment saved. Writes docs/RESULTS_2026.md and
web/src/real-change.json. Only averages of forecast error leave here, never demand.
"""

import argparse
import json
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from baselines.report import INPUTS, LABEL, gpu, table, title
from baselines.run_models import NOVEMBERS, SPECS, defaults, find_runs, key
from clockbreak import metrics, predictions
from clockbreak.data import load_demand
from clockbreak.evaluate import ROOT, get_period, november_change

from .experiment import NEXT_DAYS, OUT, USABLE_AFTER
from .jump import ALL_HOURS, CONTROL, jump_table
from .report import LABELS

MAIN = [("lightgbm", "clock"), ("transformer", "clock"), ("scratch-net", "clock")]
CHANGED = ("BC", "AB")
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


def gains(daily: pd.DataFrame) -> pd.DataFrame:
    """Points of MAPE each repair gained over doing nothing in the 14 days after it could go into use."""
    daily = daily[daily["world"] == "real"].drop_duplicates(["year", "region", "window_date", "method", "days"])
    change = pd.to_datetime(daily["year"].map({y: november_change(y) for y in daily["year"].unique()}))
    daily = daily.assign(age=(pd.to_datetime(daily["window_date"]) - change).dt.days)
    untouched = daily[daily["method"] == "none"].set_index(["year", "region", "age"])["mape"]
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


def repair_rows(model: str, feature_set: str) -> pd.DataFrame:
    """One row per region, repair and number of new days: 2026 next to the lowest and highest ordinary winter."""
    name = f"repair-{model}-{feature_set}"
    files = [f for folder in (OUT / name, OUT / f"real-{name}") for f in sorted(folder.glob("*.csv"))]
    g = gains(pd.concat([pd.read_csv(f, parse_dates=["window_date"]) for f in files], ignore_index=True))
    now, past = g[g["year"] == YEAR], g[g["year"].isin(PAST)]
    spread = past.groupby(["region", "method", "days"])["gain"].agg(["min", "median", "max", "size"]).reset_index()
    if (spread["size"] != len(PAST)).any():
        raise SystemExit(f"{name}: needs all of {PAST[0]}-{PAST[-1]}")
    out = now.drop(columns="year").merge(spread.drop(columns="size"), on=["region", "method", "days"])
    helped = (out["gain"] > out["max"]) & (out["method"] != "shift_clock")
    return out.assign(model=model, feature_set=feature_set, helped=helped)


def signed(v) -> str:
    return f"{v:+.2f}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--unseal", action="store_true", required=True, help="the owner's decision only")
    p.parse_args(argv)
    sealed_version, data = load_demand().version, load_demand(unseal=True)
    runs = defaultdict(lambda: defaultdict(dict))  # (model, inputs) -> year -> seed -> run
    for r in reversed(find_runs(sealed_version, "final") + find_runs(data.version, "change")):
        model, inputs, seed, period, settings = key(r)
        if period.startswith("nov-") and settings == defaults(model):
            runs[model, inputs][int(period[-4:])][seed] = r

    scored = {}
    for who, years in runs.items():
        for year, seeds in years.items():
            files = [ROOT / "data" / "predictions" / f"{r.info.run_id}.parquet" for r in seeds.values()]
            scored[who, year] = average([metrics.score_rows(predictions.read(f), data) for f in files])
    years = (*PAST, YEAR)
    order = [w for w in ((m, fs) for m in SPECS for fs in INPUTS) if w in runs]
    if gaps := [(w, y) for w in order for y in years if (w, y) not in scored]:
        raise SystemExit(f"missing runs: {gaps}")

    combined = {y: average([scored[w, y] for w in MAIN]) for y in years}
    whole = {y: compare(combined[y], y) for y in years}
    week = {y: compare(combined[y], y, 7) for y in years}

    def pick(tables, region, hour=ALL_HOURS, column="jump_minus_ontario"):
        return {y: float(t.loc[(region, hour), column]) for y, t in tables.items()}

    def past_of(values):
        return [values[y] for y in PAST]

    def against(values):
        old = past_of(values)
        rank = 1 + sum(v > values[YEAR] for v in old)
        return [signed(values[YEAR]), f"{signed(min(old))} to {signed(max(old))}", f"{rank} of {len(years)}"]

    each = {w: {y: compare(scored[w, y], y) for y in years} for w in order}
    regions = (*CHANGED, CONTROL)
    main_values = {r: pick(whole, r) for r in CHANGED}
    verdicts = {r: verdict(v[YEAR], past_of(v)) for r, v in main_values.items()}

    # The hour that stands out most, held against the largest such hour of each ordinary year.
    hours = {r: {y: max(pick({y: whole[y]}, r, h)[y] for h in range(24)) for y in years} for r in CHANGED}
    peak = {r: max(range(24), key=lambda h, r=r: whole[YEAR].loc[(r, h), "jump_minus_ontario"]) for r in CHANGED}

    repairs = pd.concat([repair_rows("lightgbm", "clock"), repair_rows("lightgbm", "clock_sun"),
                         repair_rows("scratch-net", "clock")], ignore_index=True)  # fmt: skip

    change_runs = [(w, s, r) for w in order for s, r in sorted(runs[w][YEAR].items())]
    dates = sorted(datetime.fromtimestamp(r.info.start_time / 1000, UTC) for *_, r in change_runs)
    commits = sorted({r.data.tags["git_commit"][:7] for *_, r in change_runs})
    out = [
        "# Results: the real change of 1 November 2026\n",
        "Written by `python -m adapt.real_change --unseal`. Don't edit by hand. The rules were committed before "
        "November 2026 was opened: [decisions/06](decisions/06-judging-november-2026.md).\n",
        f"Real data, `data_version` {data.version} with November 2026 opened. Runs of {dates[0]:%Y-%m-%d} to "
        f"{dates[-1]:%Y-%m-%d} UTC on Windows 11, {gpu()}, from commits {', '.join(commits)}.\n",
        "```\nuv run --no-sync python -m baselines.run_models change --unseal --model <each model>\n"
        "python -m adapt.experiment repair --unseal --years 2026 --train-years 5 --model <LightGBM or scratch-net>\n"
        "python -m adapt.experiment repair --real-only --years 2016-2025 --train-years 5 --model <scratch-net>\n"
        "python -m adapt.real_change --unseal\n```\n",
        "All numbers are points of MAPE. A rise is the 28 days after 1 November against the 28 before. "
        "\"Beyond Ontario\" takes off Ontario's rise. Ranges are 95%, from resampled weeks, and rough: 28 days is "
        "four blocks.\n",
        "## 1. Did forecasts get worse?\n",
        "The three models trained here, told only the clock hour, averaged.\n",
        table(["Region", "Rise beyond Ontario, 2026", "Range", "Ten ordinary Novembers", "Rank, 1 = worst", "Verdict"],
              [[LABEL[r], against(v)[0],
                "[{:+.2f}, {:+.2f}]".format(*(whole[YEAR].loc[(r, ALL_HOURS), f"jump_minus_ontario_{e}"]
                                              for e in ("lo", "hi"))),
                *against(v)[1:], verdicts[r]] for r, v in main_values.items()]),
        "Every year. The first three columns are plain rises, before taking off Ontario's.\n",
        table(["Year", *(f"{LABEL[r]}" for r in regions), *(f"{LABEL[r]} beyond Ontario" for r in CHANGED)],
              [[y, *(signed(whole[y].loc[(r, ALL_HOURS), "jump"]) for r in regions),
                *(signed(main_values[r][y]) for r in CHANGED)] for y in years]),
        "### Side numbers, not used for the verdict\n",
        "Many are shown, so some will look unusual by chance.\n",
        table(["What", "Region", "2026", "Ten ordinary Novembers", "Rank, 1 = worst"],
              [["First 7 days after the change", LABEL[r], *against(pick(week, r))] for r in CHANGED]
              + [[f"Hour that rose most (2026: {peak[r]:02d}:00)", LABEL[r], *against(hours[r])] for r in CHANGED]),
        "Each model alone, rise beyond Ontario:\n",
        table(["Model", "Inputs", "Region", "2026", "Ten ordinary Novembers", "Rank, 1 = worst"],
              [[*title(w), LABEL[r], *against(pick(each[w], r))] for w in order for r in CHANGED]),
        "Average error in the 28 days before and after, 2026:\n",
        table(["Model", "Inputs", *(LABEL[r] for r in regions)],
              [[*title(w), *("{:.2f} → {:.2f}".format(*each[w][YEAR].loc[(r, ALL_HOURS), ["mape_before", "mape_after"]])
                             for r in regions)] for w in order]),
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
        f"Chance alone would give about {len(tried) / (len(PAST) + 1):.0f}, though neighbouring cells aren't "
        "independent.\n",
        "Shifting the clock input does nothing in an ordinary winter, or in Ontario, so it has a range instead.\n",
        "## MLflow runs\n",
        table(["Model", "Inputs", "Seed", "Run"], [[*title(w), s, f"`{r.info.run_id}`"] for w, s, r in change_runs]),
    ]
    (ROOT / "docs" / "RESULTS_2026.md").write_text("\n".join(out), encoding="utf-8", newline="\n")

    def rounded(v):
        return round(float(v), 3)

    page = {
        "written": str(date.today()),
        "rises": [
            {"year": y, **{r: rounded(whole[y].loc[(r, ALL_HOURS), "jump"]) for r in regions},
             "beyond": {r: rounded(main_values[r][y]) for r in CHANGED}} for y in years
        ],
        "verdicts": verdicts,
        "models": [
            {"model": w[0], "inputs": w[1],
             **{r: [rounded(v) for v in each[w][YEAR].loc[(r, ALL_HOURS), ["mape_before", "mape_after"]]]
                for r in regions}} for w in order
        ],
        "repairs": [
            {"model": c.model, "region": c.region, "method": c.method, "days": int(c.days), "helped": bool(c.helped),
             **{k: rounded(getattr(c, k)) for k in ("gain", "lo", "hi", "min", "median", "max")}}
            for c in repairs[repairs["feature_set"] == "clock"].itertuples()
        ],
    }  # fmt: skip
    (ROOT / "web" / "src" / "real-change.json").write_text(json.dumps(page, indent=1) + "\n", "utf-8", newline="\n")
    print(json.dumps({"verdicts": verdicts, "beyond": {r: v[YEAR] for r, v in main_values.items()}}, indent=1))


if __name__ == "__main__":
    main()
