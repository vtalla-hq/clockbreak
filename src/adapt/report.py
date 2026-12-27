"""Write docs/RESULTS_ADAPT.md from the files adapt.experiment and adapt.jump saved. No number is typed by hand.

uv run python -m adapt.report
"""

import argparse
import platform
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from clockbreak.data import load_demand
from clockbreak.evaluate import ROOT, november_change

from . import drift, repair
from .experiment import OUT, damage_by_age, drift_table, recovery_table, right_away_table
from .jump import ALL_HOURS, CONTROL, normal_range
from .simulate import change_size, split_check

LABELS = {
    "none": "do nothing",
    "retrain": "retrain",
    "fine_tune_last_layer": "fine-tune last layer",
    "shift_clock": "shift clock input 1 h",
    "reweight_recent": "reweight recent days",
}


def table(df: pd.DataFrame) -> str:
    rows = [list(df.columns), ["---"] * len(df.columns), *df.astype(str).to_numpy().tolist()]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def ranged(df: pd.DataFrame, column: str, digits: int) -> pd.Series:
    def one(r):
        if np.isnan(r[column]):
            return "no clear damage"
        return f"{r[column]:+.{digits}f} [{r[column + '_lo']:+.{digits}f}, {r[column + '_hi']:+.{digits}f}]"

    return df.apply(one, axis=1)


def read(folder: Path) -> pd.DataFrame:
    parts = [pd.read_csv(p, parse_dates=["window_date"]) for p in sorted(folder.glob("*.csv"))]
    return pd.concat(parts, ignore_index=True)


def repairs(t: pd.DataFrame, days: list[int]) -> pd.DataFrame:
    """One line per method and region, one column per number of new days. Points of MAPE recovered, net."""
    t = t[t["method"] != "none"].assign(cell=lambda d: ranged(d, "net", 2))
    out = []
    for region in ("BC", "AB"):
        for method in [m for m in repair.METHODS if m in set(t["method"])]:
            row = {"Region": region, "Repair": LABELS[method]}
            part = t[(t["region"] == region) & (t["method"] == method)]
            for n in days:
                cell = part[(part["days"] == n) | ((part["days"] == 0) & (part.get("new_days", n) == n))]
                row[f"{n} days"] = cell["cell"].iloc[0]
            out.append(row)
    return pd.DataFrame(out)


def winters(daily: pd.DataFrame) -> str:
    return f"{daily['year'].nunique()} winters, {daily['year'].min()}-{daily['year'].max()}."


def runs(daily: pd.DataFrame) -> str:
    ids = daily.drop_duplicates("year").sort_values("year")
    return ", ".join(f"{y} `{r}`" for y, r in zip(ids["year"], ids["run_id"], strict=True))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machine", default=f"{platform.system()} {platform.release()}, {platform.processor()}, CPU only")
    p.add_argument("--commands", type=Path, required=True, help="text file with the commands that made the inputs")
    a = p.parse_args(argv)
    data = load_demand()
    out = [
        "# Results: repairs, simulated clock changes and the drift alarm",
        f"Written by `python -m adapt.report` on {date.today()}. {a.machine}, at most 4 threads. "
        f"Data: {data.label}, version `{data.version}`, sealed (nothing from 1 November 2026 on was read).",
        "**Every clock change on this page marked SIMULATED never happened.** Real demand from past winters was "
        "altered to look as if BC and Alberta had skipped that year's fall-back. The method and what it cannot "
        "capture are at the top of `src/adapt/simulate.py`. These numbers say nothing yet about November 2026.",
        "```\n" + a.commands.read_text().strip() + "\n```",
        "Ranges are 95%. Pooled tables resample whole years, then 7-day blocks inside each year (2,000 draws).",
        "## 1. Can the simulation tell habits from the sun?",
        "Error of the fitted daily shape (percent) in the 28 days after a real clock change, which the fit never saw. "
        "If people follow the clock, using the real clock must beat pretending the clocks hadn't moved.",
    ]
    years = range(2011, 2026)
    check = pd.DataFrame([
        {"Region": r, **split_check(data, r, november_change(y))} for y in years for r in ("BC", "AB", CONTROL)
    ])  # fmt: skip
    check["better"] = check["real_clock"] < check["old_clock"]
    g = check.groupby("Region").agg(real=("real_clock", "mean"), old=("old_clock", "mean"), better=("better", "sum"))
    g = g.reset_index().round(2)
    g["better"] = g["better"].astype(str) + f" of {len(years)}"
    g.columns = ["Region", "Real clock", "Old clock", f"Years real clock won, {years[0]}-{years[-1]}"]
    out.append(table(g))
    size = pd.DataFrame([
        {"Region": r, **change_size(data, november_change(y), r)} for y in range(2016, 2026) for r in ("BC", "AB")
    ]).groupby("Region").mean().round(2).reset_index()  # fmt: skip
    size.columns = ["Region", "Next to the same moment", "Next to the same clock hour"]
    out += [
        "**How big is the simulated change?** Mean percent difference between simulated and real demand in the 28 days "
        "after, 2016-2025. The second column is what is new to a model that is told the clock hour: only the sun, the "
        "temperature and leftover noise have moved against the clock.",
        table(size),
    ]

    for folder in sorted(OUT.glob("drift-*")):
        daily = read(folder)
        title = f"{daily['model'].iloc[0]}, {daily['feature_set'].iloc[0]} inputs"
        t = damage_by_age(daily[daily["region"] != CONTROL])
        t["cell"] = ranged(t, "damage", 2)
        t = t.pivot(index="span", columns="region", values="cell").loc[t["span"].unique(), ["BC", "AB"]].reset_index()
        out += [
            f"## 2. SIMULATED: what an untouched model loses ({title})",
            f"Extra MAPE in points against the same days of the real winter, by days since the change. "
            f"{winters(daily)}",
            table(t.rename(columns={"span": "Days since change"})),
        ]

    for folder in sorted(OUT.glob("repair-*")):
        daily = read(folder)
        days = sorted(set(daily["days"]) - {0})
        title = f"{daily['model'].iloc[0]}, {daily['feature_set'].iloc[0]} inputs"
        soon, later = right_away_table(daily), recovery_table(daily)
        damage = soon[(soon["method"] == "none") & (soon["region"] != CONTROL)]
        damage = damage.assign(cell=ranged(damage, "damage", 2)).pivot(
            index="region", columns="new_days", values="cell"
        )
        damage = damage.loc[["BC", "AB"]].rename(columns=lambda n: f"{n} days").reset_index()
        share = later[(later["method"] == "none") & (later["region"] != CONTROL)]
        share = "; ".join(f"{r}: {c}" for r, c in zip(share["region"], ranged(share, "damage", 2), strict=True))
        pct = soon[(soon["method"] != "none") & (soon["region"] != CONTROL)].dropna(subset="recovered")
        pct = pct.assign(cell=ranged(pct, "recovered", 0), method=pct["method"].map(LABELS))
        pct = pct[["region", "new_days", "method", "cell"]]
        pct.columns = ["Region", "Days of new data", "Repair", "Percent of damage recovered"]
        out += [
            f"## 3. SIMULATED: days of new data versus error recovered ({title})",
            f"{winters(daily)} Points of MAPE recovered: "
            "positive is better. The gain the same repair makes in the real winter, where nothing broke, is taken off.",
            "**The 14 days after each repair could go into use** (columns cover different days):",
            table(repairs(soon, days)),
            "Damage to the untouched model on those same days:",
            table(damage.rename(columns={"region": "Region"})),
            "As a share of the damage, only where the damage range lies above zero:",
            table(pct) if len(pct) else "Nowhere: no damage range lies above zero, so no share is given.",
            f"**The same days for every repair**, from day 32 to 22 December. Damage left by then: {share}.",
            table(repairs(later, days)),
            f"MLflow runs: {runs(daily)}",
        ]

    for folder in sorted(OUT.glob("drift-*")):
        daily = read(folder)
        t = drift_table(daily)
        title = f"{daily['model'].iloc[0]}, {daily['feature_set'].iloc[0]} inputs"
        rows = []
        for region, d in t.groupby("region"):
            changed = region != CONTROL

            def caught(column, d=d):
                late = d[column] > 28
                hits = d.loc[d[column].notna() & ~late, column]
                return f"{len(hits)} of {len(d)}" + (f", median {hits.median():.0f} days" if len(hits) else "")

            rows.append({
                "Region": region, "Years judged": f"{d['year'].min()}-{d['year'].max()}",
                "False alarms per normal year": f"{365 * d['false_alarms'].sum() / d['watched_days'].sum():.2f}",
                "Worst year": int(d["false_alarms"].max()),
                "Rang within 28 days, SIMULATED change": caught("delay_simulated") if changed else "not changed",
                "Rang within 28 days, real winter": caught("delay_real"),
            })  # fmt: skip
        by_year = t[["year", "region", "threshold", "false_alarms", "delay_simulated", "delay_real"]].copy()
        for c in ("delay_simulated", "delay_real"):
            by_year[c] = by_year[c].map(lambda v: "none" if pd.isna(v) else f"{v:.0f}")
        out += [
            f"## 4. Drift alarm ({title})",
            f"CUSUM on daily error next to the {drift.REFERENCE_DAYS} days ending {drift.GAP_DAYS + 1} days earlier. "
            f"Each year's threshold is the lowest that gave at most {drift.TARGET:g} false alarm per region-year on "
            "earlier years only. Delay runs from midnight of the change to the publication of the day that rang.",
            table(pd.DataFrame(rows)),
            "The last column is the honest comparison: alarms in those same weeks when nothing had changed.",
            "<details><summary>Every year (delays in days, to 31 December)</summary>\n\n"
            + table(by_year) + "\n\n</details>",
            f"MLflow runs: {runs(daily)}",
        ]  # fmt: skip

    past = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("jump-*.csv"))], ignore_index=True)
    n = normal_range(past).round(2)
    n["years"] = n["years"].astype(int)
    out += [
        "## 5. Real past Novembers: the normal-year check",
        "Rise in MAPE from the 28 days before the change to the 28 after, minus Ontario's, in points. Every region "
        "changed its clocks, so this is how big the difference gets with no law change. A 2026 value inside these "
        "limits is not evidence of a break.",
        table(n.rename(columns={"range_excludes_zero": "years whose own 95% range left out zero"})),
    ]
    for (model, features), m in past.groupby(["model", "feature_set"], sort=False):
        whole = m[(m["local_hour"] == ALL_HOURS)].set_index(["year", "region"])
        lines = []
        for y in sorted(m["year"].unique()):
            row = {"Year": y, "Ontario jump": f"{whole.loc[(y, CONTROL), 'jump']:+.2f}"}
            for r in ("BC", "AB"):
                w = whole.loc[(y, r)]
                row[f"{r} jump"] = f"{w['jump']:+.2f}"
                row[f"{r} minus Ontario"] = ranged(w.to_frame().T, "jump_minus_ontario", 2).iloc[0]
            lines.append(row | {"MLflow run": f"`{whole.loc[(y, CONTROL), 'run_id']}`"})
        hourly = m[(m["local_hour"] != ALL_HOURS) & (m["region"] != CONTROL)]
        h = hourly.groupby(["local_hour", "region"])["jump_minus_ontario"].agg(["min", "median", "max"]).round(2)
        cells = h.apply(lambda r: f"{r['median']:+.2f} ({r['min']:+.2f} to {r['max']:+.2f})", axis=1).unstack()
        cells = cells[["BC", "AB"]].reset_index()
        cells.columns = ["Local hour", "BC minus Ontario", "AB minus Ontario"]
        out += [
            f"### {model}, {features} inputs",
            table(pd.DataFrame(lines)),
            "<details><summary>By hour of day: median year (lowest to highest year)</summary>\n\n"
            + table(cells) + "\n\n</details>",
        ]  # fmt: skip
    out += [
        "## Limits",
        "- The size of the simulated effect rests on a fitted split of demand into habit and sun. It is an assumption, "
        "not a measurement.\n"
        "- The \"14 days after\" and \"days since the change\" tables, and the sun and UTC inputs, were added after "
        "earlier results showed almost no damage from day 32 on with clock inputs.\n"
        "- Repair settings (share of repeated days, tuning steps, learning rate) were fixed in advance and not tuned. "
        "Better ones may exist.\n"
        "- `tiny-net-stand-in` is a small network that exercises the last-layer repair. It is not one of the project's "
        "compared models.\n"
        "- LightGBM ran with lighter settings and 5 training years here to keep the runs affordable; its scores aren't "
        "comparable with those in other result files.\n"
        "- The alarm can't watch the first ten weeks of a year while its reference fills.",
    ]  # fmt: skip
    path = ROOT / "docs" / "RESULTS_ADAPT.md"
    path.write_text("\n\n".join(out) + "\n", encoding="utf8", newline="\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
