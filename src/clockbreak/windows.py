"""Forecast windows. This is the one place that decides which demand a model may see."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .config import HISTORY_HOURS, HORIZON, ISSUE_LEAD_HOURS, REGIONS
from .data import Demand, local_midnight
from .features import feature_names, known_features

HOUR = pd.Timedelta(hours=1)
MAX_LAG_DAYS = 28


@dataclass(frozen=True)
class _Series:
    load: np.ndarray  # MW by position on an unbroken hourly grid
    x: np.ndarray  # features known in advance, same positions
    wall: np.ndarray  # wall-clock hours since 1970 at each position
    first_at_wall: np.ndarray  # wall hour (minus wall[0]) -> first position showing it


def _wall_lookup(wall: np.ndarray) -> np.ndarray:
    """In spring one wall hour never happens: point it at the hour that follows. In fall take the first."""
    return np.searchsorted(np.maximum.accumulate(wall), np.arange(wall[0], wall.max() + 1))


@dataclass(frozen=True)
class WindowSet:
    """`rows` has one line per region and local day. Demand after a row's data_cutoff_utc never leaves here,
    except through targets()."""

    rows: pd.DataFrame
    feature_names: list[str]
    _series: dict[str, _Series]
    _hidden: bool = False

    def __len__(self):
        return len(self.rows)

    def subset(self, keep) -> "WindowSet":
        return replace(self, rows=self.rows[keep].reset_index(drop=True))

    def without_targets(self) -> "WindowSet":
        return replace(self, _hidden=True)

    def complete(self) -> "WindowSet":
        """Only windows with every target present; use for training."""
        return self.subset(~np.isnan(self.targets()).any(axis=1))

    def history(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(HISTORY_HOURS,) MW and (HISTORY_HOURS, F) features, ending at the last hour already published.
        Gaps in the source are NaN."""
        row = self.rows.iloc[i]
        s = self._series[row["region"]]
        part = slice(row["known_end"] - HISTORY_HOURS, row["known_end"])
        return s.load[part].astype("float32"), s.x[part]

    def future_x(self, i: int) -> np.ndarray:
        """(HORIZON, F) features of the hours being forecast."""
        row = self.rows.iloc[i]
        return self._series[row["region"]].x[row["start"] : row["start"] + HORIZON]

    def target(self, i: int) -> np.ndarray:
        if self._hidden:
            raise RuntimeError("targets are hidden while predicting")
        row = self.rows.iloc[i]
        return self._series[row["region"]].load[row["start"] : row["start"] + HORIZON]

    def targets(self) -> np.ndarray:
        """(len, HORIZON) MW."""
        return np.array([self.target(i) for i in range(len(self))]).reshape(len(self), HORIZON)

    def lagged(self, days: int) -> np.ndarray:
        """(len, HORIZON) MW at the same wall-clock hour `days` earlier. NaN if not yet published."""
        if not 1 <= days <= MAX_LAG_DAYS:
            raise ValueError(f"days must be 1..{MAX_LAG_DAYS}")
        out = np.full((len(self), HORIZON), np.nan)
        for i, (region, start, known_end) in enumerate(
            self.rows[["region", "start", "known_end"]].itertuples(index=False)
        ):
            s = self._series[region]
            pos = s.first_at_wall[s.wall[start : start + HORIZON] - 24 * days - s.wall[0]]
            ok = pos < known_end
            out[i, ok] = s.load[pos[ok]]
        return out

    def tabular(self) -> pd.DataFrame:
        """One row per target hour (window order, then step) for tree models. Pairs with targets().ravel()."""
        n = len(self)
        x = np.concatenate([self.future_x(i) for i in range(n)])
        out = pd.DataFrame(x, columns=self.feature_names)
        wall = np.concatenate(
            [
                self._series[r].wall[s : s + HORIZON]
                for r, s in zip(self.rows["region"], self.rows["start"], strict=True)
            ]
        )
        out["local_hour"] = wall % 24
        out["day_of_week"] = (wall // 24 + 3) % 7  # 1 January 1970 was a Thursday
        lags = {d: self.lagged(d).ravel() for d in (1, 2, 3, 4, 7, 14)}
        latest = lags[1]
        for d in (2, 3, 4):
            latest = np.where(np.isnan(latest), lags[d], latest)
        out["load_latest_same_hour"], out["load_7d"], out["load_14d"] = latest, lags[7], lags[14]
        last_day = [pd.Series(self.history(i)[0][-24:]).mean() for i in range(n)]
        out["load_mean_last_24h"] = np.repeat(last_day, HORIZON)
        return out


def build_windows(
    data: Demand,
    first_day,
    last_day,
    *,
    feature_set: str = "clock",
    weather: str = "none",
    regions=tuple(REGIONS),
    published_by: pd.Timestamp | None = None,
    feature_tz: Mapping[str, str] | None = None,
) -> WindowSet:
    """One window per region and local day in [first_day, last_day].

    published_by: keep only windows whose targets had all been published by then (use for training data).
    feature_tz: use another zone for a region's clock inputs, e.g. {"BC": "America/Los_Angeles"} keeps the old
    clock rule after November 2026. Windows themselves always follow the real local day.
    """
    days = pd.date_range(first_day, last_day, freq="D")
    names, series, rows = feature_names(feature_set, weather), {}, []
    for name in regions:
        region, load = REGIONS[name], data.load[name]
        start = pd.DatetimeIndex([local_midnight(d, region.tz) for d in days])
        issue = start - ISSUE_LEAD_HOURS * HOUR
        cutoff = issue - region.lag_hours * HOUR
        published = start + (HORIZON + region.lag_hours) * HOUR
        keep = np.ones(len(days), dtype=bool) if published_by is None else np.asarray(published <= published_by)
        if not keep.any():
            continue
        # Pad so every history slice and lag lookup stays on the grid; hours without data are NaN.
        reach = max(HISTORY_HOURS + ISSUE_LEAD_HOURS + region.lag_hours, 24 * MAX_LAG_DAYS) + 48
        grid = pd.date_range(start[0] - reach * HOUR, start[-1] + (HORIZON + 1) * HOUR, freq="h")
        tz = (feature_tz or {}).get(name, region.tz)
        wall = np.asarray((grid.tz_convert(tz).tz_localize(None) - pd.Timestamp(0)) // HOUR)
        x = known_features(name, grid, tz, feature_set, weather, data.temp[name])
        series[name] = _Series(load.reindex(grid).to_numpy(), x, wall, _wall_lookup(wall))
        rows.append(
            pd.DataFrame(
                {
                    "region": name,
                    "window_date": days,
                    "issue_utc": issue,
                    "data_cutoff_utc": cutoff,  # end of the last usable hour
                    "window_start_utc": start,
                    "start": np.asarray((start - grid[0]) // HOUR),
                    "known_end": np.asarray((cutoff - grid[0]) // HOUR),  # first position NOT usable
                }
            )[keep]
        )
    if not rows:
        raise ValueError(f"no usable windows between {first_day} and {last_day}")
    return WindowSet(pd.concat(rows, ignore_index=True), names, series)
