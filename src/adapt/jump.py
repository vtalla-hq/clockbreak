"""Did error jump at the November clock change more than Ontario's did, and at which hours?

    uv run python -m adapt.jump --model baselines.naive:SameHourLastWeek --years 2015-2025

Past Novembers are the normal-year check: every region changed its clocks, so any jump beyond Ontario's is the size
of difference that turns up without a law change. nov-2026 needs --unseal, which is the owner's decision only.
"""

import argparse
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from clockbreak import metrics, predictions
from clockbreak.data import load_demand
from clockbreak.evaluate import ROOT, evaluate, get_period, load_model

CONTROL = "ON_EX_NW"
ALL_HOURS = -1


def _side(scored: pd.DataFrame, days: pd.DatetimeIndex, seed: int):
    part = scored[scored["window_date"].isin(days)]
    return part["ape"].mean(), metrics.bootstrap_means(part, days, seed=seed)


def jump_table(scored: pd.DataFrame, change: date, first_day: date, last_day: date) -> pd.DataFrame:
    """One row per region and local hour, plus local_hour -1 for the whole day. Percentage points of MAPE.

    Regions and hours share the resampled days, so jump_minus_ontario has a paired range. The change day is left out.
    """
    days, cut = pd.date_range(first_day, last_day), pd.Timestamp(change)
    sides = (days[days < cut], days[days > cut])
    out, control = [], {}
    regions = sorted(scored["region"].unique(), key=lambda r: r != CONTROL)  # Ontario first
    for name in regions:
        region = scored[scored["region"] == name]
        for hour in [ALL_HOURS, *range(24)]:
            s = region if hour == ALL_HOURS else region[region["local_hour"] == hour]
            (before, d0), (after, d1) = (_side(s, d, seed) for seed, d in enumerate(sides))
            row = {"region": name, "local_hour": hour, "mape_before": before, "mape_after": after}
            jump, draws = after - before, d1 - d0
            row |= dict(zip(("jump", "jump_lo", "jump_hi"), (jump, *metrics.interval(draws)), strict=True))
            if name == CONTROL:
                control[hour] = jump, draws
            elif control:
                base, base_draws = control[hour]
                row["jump_minus_ontario"] = jump - base
                row["jump_minus_ontario_lo"], row["jump_minus_ontario_hi"] = metrics.interval(draws - base_draws)
            out.append(row)
    return pd.DataFrame(out)


def november(model, data, year: int, out_dir: Path = ROOT / "data" / "predictions") -> pd.DataFrame:
    """Train, forecast and compare one November through the harness, so the run is in MLflow and leak-checked."""
    run_id, _ = evaluate(model, data, f"nov-{year}", out_dir)
    period = get_period(f"nov-{year}", data)
    scored = metrics.score_rows(predictions.read(out_dir / f"{run_id}.parquet"), data)
    table = jump_table(scored, period.change, period.first_day, period.last_day)
    return table.assign(year=year, model=model.name, feature_set=model.feature_set, run_id=run_id)


def normal_range(past: pd.DataFrame) -> pd.DataFrame:
    """Spread of jump_minus_ontario over past Novembers. A 2026 value inside it is not news.

    `range_excludes_zero` counts years whose own bootstrap range left out zero although nothing unusual happened.
    """
    p = past[(past["local_hour"] == ALL_HOURS) & (past["region"] != CONTROL)]
    p = p.assign(excludes=(p["jump_minus_ontario_lo"] > 0) | (p["jump_minus_ontario_hi"] < 0))
    g = p.groupby(["model", "feature_set", "region"])
    return g.agg(
        years=("year", "size"),
        lowest=("jump_minus_ontario", "min"),
        median=("jump_minus_ontario", "median"),
        highest=("jump_minus_ontario", "max"),
        range_excludes_zero=("excludes", "sum"),
    ).reset_index()


def parse_years(text: str) -> list[int]:
    m = re.fullmatch(r"(\d{4})(?:-(\d{4}))?", text)
    if not m:
        raise argparse.ArgumentTypeError(f"expected YYYY or YYYY-YYYY, got {text!r}")
    return list(range(int(m[1]), int(m[2] or m[1]) + 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="module:Class of a Forecaster")
    p.add_argument("--feature-set", choices=["clock", "clock_sun"], default="clock")
    p.add_argument("--years", type=parse_years, required=True)
    p.add_argument("--by-hour", action="store_true", help="print every local hour too")
    p.add_argument("--unseal", action="store_true", help="read demand from 1 Nov 2026 on; the owner's decision only")
    p.add_argument("--csv", type=Path, help="also save the full table here")
    a = p.parse_args(argv)
    data = load_demand(unseal=a.unseal)
    table = pd.concat([november(load_model(a.model, feature_set=a.feature_set), data, y) for y in a.years])
    if a.csv:
        table.to_csv(a.csv, index=False)
    shown = table if a.by_hour else table[table["local_hour"] == ALL_HOURS]
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        print(f"{data.label.upper()} data {data.version}; percentage points; local_hour -1 is the whole day")
        print(shown.round(2).to_string(index=False))
        if len(a.years) > 1:
            print(normal_range(table).round(2).to_string(index=False))
    assert np.isfinite(shown["jump"]).all()


if __name__ == "__main__":
    main()
