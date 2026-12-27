"""SIMULATED clock changes on past demand. Nothing made here is an observation.

The question: what would demand have looked like in winter Y if a region had skipped that year's fall-back, as BC
and Alberta did in 2026?

1. Fit log demand on earlier years: habit(clock hour, day type) + sun(height, part of the clock day) + temperature,
   with one free level per week. Habit and sun can be told apart because the clock changes and the seasons move one
   against the other.
2. From the skipped change on, work out that fitted value twice for each real hour: under the clock people had, and
   under the clock that never fell back. Only the clock hour and day type move. The sun and the temperature stay.
3. Multiply real demand by the ratio. The level, weather response and leftover noise of the real winter all survive.

So a 18:00 habit moves one hour earlier in real time, into a lighter hour. What this cannot capture:
- people changing their habits (shops, schools or farms choosing new hours) or reacting to the news of the change;
- heating that follows people's schedules: the temperature response is not moved;
- leftover noise that really follows the clock: it stays with the sun, so the shift is a little too weak;
- parts of a region with other rules, such as BC's Peace region, which never changed its clocks;
- anything else that made 2026 unusual. The size of the simulated effect rests on the fitted split, not on evidence.
"""

import io
import struct
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from clockbreak.config import REGIONS
from clockbreak.data import HOUR, Demand, local_midnight
from clockbreak.features import _holidays, solar_elevation

FIT_YEARS = 4
MONTHS = (9, 10, 11, 12, 1, 2, 3, 4)  # both clocks appear; summer cooling, which follows neither neatly, does not
SUN_KNOTS = np.array([-12.0, -6.0, 0.0, 6.0, 15.0, 30.0, 45.0])


def _transitions(tz: str) -> list[tuple[pd.Timestamp, int, int]]:
    """(moment, offset before, offset after) in seconds, 2000 to 2030."""
    hours = pd.date_range("2000-01-01", "2030-01-01", freq="h", tz="UTC")
    wall = hours.tz_convert(tz).tz_localize(None)
    offset = np.asarray((wall - hours.tz_localize(None)) // pd.Timedelta(seconds=1))
    at = np.flatnonzero(np.diff(offset)) + 1
    return [(hours[i], int(offset[i - 1]), int(offset[i])) for i in at]


def fall_back(name: str, change: date) -> pd.Timestamp:
    """The moment this region's clocks really changed on `change`."""
    tz = REGIONS[name].tz
    lo, hi = local_midnight(change, tz), local_midnight(change + timedelta(days=1), tz)
    moments = [t for t, *_ in _transitions(tz) if lo <= t < hi]
    if not moments:
        raise ValueError(f"{name} did not change its clocks on {change}, so there is no change to skip")
    return moments[0]


def stopped_clock(name: str, change: date) -> ZoneInfo:
    """The region's real clock until `change`, then no further changes.

    Built as a time zone file in memory because pandas only applies changing offsets for real ZoneInfo objects.
    """
    stop = fall_back(name, change)
    past = [t for t in _transitions(REGIONS[name].tz) if t[0] < stop]
    offsets = sorted({o for _, a, b in past for o in (a, b)})
    names = b"".join(b"%+03d\0" % (o // 3600) for o in offsets)
    header = b"TZif" + b"\0" * 16 + struct.pack(">6l", 0, 0, 0, len(past), len(offsets), len(names))
    body = struct.pack(f">{len(past)}l", *(int(t.timestamp()) for t, *_ in past))
    body += bytes(offsets.index(after) for *_, after in past)
    # The lower offset is standard time.
    body += b"".join(struct.pack(">lBB", o, i > 0, 4 * i) for i, o in enumerate(offsets))
    return ZoneInfo.from_file(io.BytesIO(header + body + names), key=f"simulated/{name}-stopped-{change}")


@contextmanager
def clocks(zones: Mapping[str, ZoneInfo]):
    """Make the whole harness (windows, features, leak check, scores) use these legal clocks for a while."""
    saved = {name: REGIONS[name] for name in zones}
    try:
        for name, tz in zones.items():
            REGIONS[name] = replace(saved[name], tz=tz)
        yield
    finally:
        REGIONS.update(saved)


def _human_columns(name: str, hours: pd.DatetimeIndex, tz) -> np.ndarray:
    """Everything that depends on the clock on the wall: habits, and the sun's effect by part of the clock day."""
    local = hours.tz_convert(tz)
    hour = np.asarray(local.hour)
    days, inverse = np.unique(local.tz_localize(None).normalize(), return_inverse=True)
    hol = _holidays(REGIONS[name].holidays)
    kind = np.array([2 if d.day_of_week == 6 or d.date() in hol else int(d.day_of_week == 5)
                     for d in pd.DatetimeIndex(days)])[inverse]  # fmt: skip
    habit = np.zeros((len(hours), 72))
    habit[np.arange(len(hours)), 24 * kind + hour] = 1
    region = REGIONS[name]
    height = solar_elevation(hours, region.lat, region.lon)
    # Column k rises from 0 to 1 between knots k and k+1, so the fit is a bent line in sun height.
    ramps = np.clip((height[:, None] - SUN_KNOTS[:-1]) / np.diff(SUN_KNOTS), 0, 1)
    # Darkness matters when people are awake, so night, morning and the rest of the day get their own line.
    part = np.select([hour < 5, hour < 12], [0, 1], 2)
    sun = np.concatenate([ramps * (part == p)[:, None] for p in range(3)], axis=1)
    return np.concatenate([habit, sun], axis=1)


@dataclass(frozen=True)
class Split:
    """The fitted habit and sun parts for one region."""

    name: str
    coef: np.ndarray
    fitted_until: pd.Timestamp

    def human(self, hours: pd.DatetimeIndex, tz) -> np.ndarray:
        """Log demand from habit and sun, up to a constant."""
        return _human_columns(self.name, hours, tz) @ self.coef


def fit_split(data: Demand, name: str, until: pd.Timestamp, years: int = FIT_YEARS) -> Split:
    """Least squares on the `years` before `until`. Hours without demand or temperature are left out."""
    s = data.load[name]
    s = s[(s.index >= until - pd.DateOffset(years=years)) & (s.index < until)].dropna()
    local = s.index.tz_convert(REGIONS[name].tz)
    temp = data.temp[name].reindex(s.index).to_numpy()
    keep = local.month.isin(MONTHS) & ~np.isnan(temp)
    s, temp = s[keep], temp[keep]
    if len(s) < 24 * 200:
        raise ValueError(f"{name}: only {len(s)} usable hours before {until}, too few to tell habit from sun")
    x = _human_columns(name, s.index, REGIONS[name].tz)
    x = np.column_stack([x, np.clip(15 - temp, 0, None), np.clip(temp - 18, 0, None)])
    week = np.asarray((s.index - pd.Timestamp("2000-01-03", tz="UTC")) // pd.Timedelta(days=7))
    x, y = pd.DataFrame(x), pd.Series(np.log(s.to_numpy()))
    x, y = x - x.groupby(week).transform("mean"), y - y.groupby(week).transform("mean")
    coef = np.linalg.lstsq(x.to_numpy(), y.to_numpy(), rcond=1e-8)[0]
    return Split(name, coef[:-2], until)


@dataclass(frozen=True)
class Simulated:
    """Use `data` only inside `with clocks(world.zones)`."""

    data: Demand
    zones: dict[str, ZoneInfo]
    old_rule: dict[str, str]  # feature_tz for the "shift the clock by an hour" repair
    scenario: str  # goes in the prediction file; always starts with "simulated:"


def skip_fall_back(data: Demand, change: date, regions=("BC", "AB")) -> Simulated:
    """Demand as if `regions` had left their clocks alone on `change` and ever after."""
    load, zones = dict(data.load), {}
    for name in regions:
        moment = fall_back(name, change)
        split = fit_split(data, name, moment)
        zones[name] = stopped_clock(name, change)
        s = load[name]
        after = s.index[s.index >= moment]
        ratio = np.exp(split.human(after, zones[name]) - split.human(after, REGIONS[name].tz))
        load[name] = pd.concat([s[s.index < moment], s[after] * ratio]).asfreq("h")
    scenario = f"simulated:no-fall-back-{change}:{'+'.join(regions)}"
    changed = replace(data, load=load, version=f"{data.version}+{scenario}")
    return Simulated(changed, zones, {name: REGIONS[name].tz for name in regions}, scenario)


def split_check(data: Demand, name: str, change: date, days: int = 28) -> dict[str, float]:
    """Does the fitted habit follow the clock? Tested on the real weeks after a real change, which the fit never saw.

    Error in percent of the shape within each day (level removed), once with the clock people had and once
    pretending the clocks hadn't moved. If habits follow the clock, the first must be clearly smaller.
    """
    moment = fall_back(name, change)
    split = fit_split(data, name, moment)
    tz = REGIONS[name].tz
    start = local_midnight(change + timedelta(days=1), tz)
    s = data.load[name].reindex(pd.date_range(start, periods=24 * days, freq="h")).dropna()
    day = np.asarray((s.index - start) // (24 * HOUR))

    def error(zone):
        left = pd.Series(np.log(s.to_numpy()) - split.human(s.index, zone))
        return float(100 * (left - left.groupby(day).transform("mean")).std())

    return {"real_clock": error(tz), "old_clock": error(stopped_clock(name, change))}


def change_size(data: Demand, change: date, name: str, days: int = 28) -> dict[str, float]:
    """How far the simulation moves demand, as mean percent, on the days after the change.

    same_moment  against the real demand of the same instant: how much the habits moved
    same_clock   against the real demand of the same day and clock hour: what is new to a model that knows the clock
    """
    sim = skip_fall_back(data, change, (name,))
    real_tz, new_tz = REGIONS[name].tz, sim.zones[name]
    first, last = change + timedelta(days=1), change + timedelta(days=days + 1)
    hours = pd.date_range(local_midnight(first, new_tz), local_midnight(last, new_tz), freq="h", inclusive="left")
    wall = hours.tz_convert(new_tz).tz_localize(None)
    new, old = sim.data.load[name].reindex(hours).to_numpy(), data.load[name]
    at_clock = old.reindex(wall.tz_localize(real_tz).tz_convert("UTC")).to_numpy()
    at_moment = old.reindex(hours).to_numpy()
    return {k: float(100 * np.nanmean(np.abs(new / v - 1))) for k, v in
            (("same_moment", at_moment), ("same_clock", at_clock))}  # fmt: skip
