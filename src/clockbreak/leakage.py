"""Prove by experiment that a forecast ignores demand it could not have had.

Wreck every demand value not yet published at issue time, forecast again, and compare. The cutoff is worked out
here from timestamps, separately from windows.py, so a mistake there shows up as a failure.
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from .config import REGIONS
from .data import Demand
from .windows import WindowSet, build_windows


class LeakError(AssertionError):
    pass


def wreck_unpublished(data: Demand, moment: pd.Timestamp) -> Demand:
    load = {}
    for name, s in data.load.items():
        published = s.index + pd.Timedelta(hours=1 + REGIONS[name].lag_hours)
        load[name] = s.where(published <= moment, s * 3 + 1000)
    return replace(data, load=load)


def check_forecaster(model, data: Demand, windows: WindowSet, per_region: int = 3, feature_tz=None) -> int:
    """Raise LeakError if any sampled forecast moves. Returns how many windows were checked."""
    checked = 0
    for name, rows in windows.rows.groupby("region"):
        picks = rows.iloc[np.unique(np.linspace(0, len(rows) - 1, per_region).astype(int))]
        for day, issue in zip(picks["window_date"], picks["issue_utc"], strict=True):
            before, after = (
                model.predict(
                    build_windows(
                        d, day, day, feature_set=model.feature_set, weather=model.weather, regions=[name],
                        feature_tz=feature_tz,
                    ).without_targets()
                )
                for d in (data, wreck_unpublished(data, issue))
            )  # fmt: skip
            if not np.allclose(before, after, rtol=1e-4, atol=0):
                raise LeakError(f"{model.name}: the {name} forecast for {day.date()} used demand published after issue")
            checked += 1
    return checked
