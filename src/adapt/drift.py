"""An alarm for "this model has started missing more than it used to".

Per region and day: z = how unusual today's log error is next to a trailing reference (56 days, ending 15 days ago so
a fresh break doesn't hide itself). A one-sided CUSUM adds up z above SLACK and rings when the total passes a
threshold, then starts again from zero.

The threshold is the only thing fitted: the lowest value that kept false alarms at or under TARGET per year on
EARLIER years. The same threshold is then judged on the next year. Settings above it were fixed before any result.
"""

from datetime import date

import numpy as np
import pandas as pd

from clockbreak.config import REGIONS

REFERENCE_DAYS, GAP_DAYS = 56, 14
SLACK = 0.5  # in z units: ignore anything smaller than half a normal day's variation
TARGET = 1.0  # false alarms per region and year
THRESHOLDS = np.round(np.arange(2, 60.5, 0.5), 1)


def daily_z(scored: pd.DataFrame) -> pd.DataFrame:
    """Columns are regions, rows are days. NaN while the reference is still filling, or on days without demand."""
    daily = scored.groupby(["window_date", "region"])["ape"].mean().unstack()
    log = np.log(daily.asfreq("D").clip(lower=1e-6))
    past = log.shift(GAP_DAYS + 1).rolling(REFERENCE_DAYS, min_periods=REFERENCE_DAYS - 7)
    return (log - past.mean()) / past.std()


def alarms(z: pd.Series, threshold: float) -> list[pd.Timestamp]:
    """Days on which the alarm rings. A missing day neither adds nor resets."""
    total, out = 0.0, []
    for day, value in z.dropna().items():
        total = max(0.0, total + value - SLACK)
        if total > threshold:
            out.append(day)
            total = 0.0
    return out


def alarms_per_year(zs: list[pd.Series], threshold: float) -> float:
    """Counted per 365 watched days, because the reference needs the first ten weeks."""
    watched = sum(int(z.notna().sum()) for z in zs)
    return 365 * sum(len(alarms(z, threshold)) for z in zs) / watched


def calibrate(earlier: list[pd.Series], target: float = TARGET) -> float:
    """Lowest threshold from which every higher one also meets the target. Pass only years before the one judged."""
    rates = np.array([alarms_per_year(earlier, h) for h in THRESHOLDS])
    too_many = np.flatnonzero(rates > target)
    first = too_many[-1] + 1 if len(too_many) else 0
    if first == len(THRESHOLDS):
        raise ValueError(f"no threshold up to {THRESHOLDS[-1]} keeps false alarms at {target} a year")
    return float(THRESHOLDS[first])


def detection_delay(z: pd.Series, change: date, threshold: float, region: str) -> int | None:
    """Days from local midnight of `change` until the alarm could really have rung, or None if it never did.

    A day's error is known once the day has ended and its last hour has been published, hence the lag.
    """
    start = pd.Timestamp(change)
    after = [d for d in alarms(z, threshold) if d >= start]
    if not after:
        return None
    return int((after[0] - start).days + 1 + np.ceil(REGIONS[region].lag_hours / 24))
