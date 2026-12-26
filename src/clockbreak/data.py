"""Read Project A's staged Parquet into one hourly series per region."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import REGIONS, SEAL_DATE

ENV_VAR = "CLOCKBREAK_STAGED_DIR"
HOUR = pd.Timedelta(hours=1)


@dataclass(frozen=True)
class Demand:
    load: dict[str, pd.Series]  # region -> MW, hourly UTC index (hour start), NaN where missing
    temp: dict[str, pd.Series]  # region -> observed deg C, may be empty
    label: str  # "staged" or "synthetic"
    version: str  # changes whenever any demand value changes
    unsealed: bool


def local_midnight(day, tz: str) -> pd.Timestamp:
    return pd.Timestamp(day).tz_localize(tz).tz_convert("UTC")


def _latest(df: pd.DataFrame, keys: list[str], hour: str) -> pd.DataFrame:
    """Newest fetched version of each row, without rows for hours that had not finished when fetched."""
    df = df[df[hour] + HOUR <= df["fetched_at_utc"]]
    return df.sort_values("fetched_at_utc", kind="stable").drop_duplicates(keys, keep="last")


def _hourly(s: pd.Series) -> pd.Series:
    s.index = pd.DatetimeIndex(s.index).tz_localize("UTC")
    return s.sort_index().asfreq("h").astype("float64")


def load_demand(staged_dir: str | Path | None = None, *, unseal: bool = False) -> Demand:
    """Demand on or after SEAL_DATE is dropped here, before anything else can see it, unless unsealed."""
    staged_dir = staged_dir or os.environ.get(ENV_VAR)
    if not staged_dir:
        raise FileNotFoundError(f"Set {ENV_VAR} to Project A's data/staged folder, or use --data synthetic")
    staged_dir = Path(staged_dir)

    raw = pd.read_parquet(
        staged_dir / "load.parquet", columns=["source", "region", "hour_start_utc", "load_mw", "fetched_at_utc"]
    )
    raw = raw[raw["region"].isin(["BC", "AB", "ON", "ON_NORTHWEST"])]
    synthetic = raw["source"].str.startswith("synthetic")
    if synthetic.any() and not synthetic.all():
        raise ValueError("load.parquet mixes synthetic and real rows")
    wide = _latest(raw, ["region", "hour_start_utc"], "hour_start_utc").pivot(
        index="hour_start_utc", columns="region", values="load_mw"
    )
    wide["ON_EX_NW"] = wide["ON"] - wide["ON_NORTHWEST"]

    load, digest = {}, hashlib.sha256()
    for name, region in REGIONS.items():
        s = _hourly(wide[name].dropna())
        s = s.where(s > 0)  # a zero or negative province total is a reporting fault
        if not unseal:
            s = s[s.index < local_midnight(SEAL_DATE, region.tz)]
        load[name] = s.rename(name)
        digest.update(f"{name}{s.index[0]}".encode() + s.to_numpy().tobytes())

    temp = {name: pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC")) for name in REGIONS}
    if (staged_dir / "weather.parquet").exists():
        w = pd.read_parquet(
            staged_dir / "weather.parquet", columns=["station", "region", "hour_utc", "temp_c", "fetched_at_utc"]
        ).dropna(subset="temp_c")
        # ON stations are all in southern Ontario, so they fit ON_EX_NW as they are.
        w = _latest(w, ["station", "hour_utc"], "hour_utc").groupby(["region", "hour_utc"])["temp_c"].mean()
        for name, region in REGIONS.items():
            if region.weather in w.index.get_level_values(0):
                temp[name] = _hourly(w.loc[region.weather])
    return Demand(load, temp, "synthetic" if synthetic.all() else "staged", digest.hexdigest()[:12], unseal)
