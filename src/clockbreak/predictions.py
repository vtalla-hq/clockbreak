"""The prediction file. Backtests, repair runs and daily live forecasts all use it."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import HORIZON, REGIONS
from .data import Demand
from .forecaster import Forecaster
from .windows import WindowSet

UTC_TIME = "datetime64[us, UTC]"
SCHEMA = {
    "run_id": "str",  # MLflow run
    "model": "str",
    "feature_set": "str",
    "weather": "str",
    "data_label": "str",  # staged | synthetic
    "data_version": "str",
    "scenario": "str",  # "real", or "simulated:<what>" for a simulated clock change
    "adapt_method": "str",  # "none" unless a repair was applied
    "adapt_days": "int64",
    "region": "str",
    "window_date": "datetime64[us]",  # local day
    "issue_utc": UTC_TIME,
    "data_cutoff_utc": UTC_TIME,
    "target_start_utc": UTC_TIME,
    "step": "int64",  # 0..23
    "local_hour": "int64",  # real wall clock, whatever clock the model was given
    "y_pred_mw": "float64",
    "created_at": UTC_TIME,  # when the forecast was really computed
}
KEYS = ["run_id", "region", "window_date", "step", "adapt_method", "adapt_days", "scenario"]


def predict(
    model: Forecaster, windows: WindowSet, data: Demand, run_id: str, scenario="real", adapt_method="none", adapt_days=0
) -> pd.DataFrame:
    y = np.asarray(model.predict(windows.without_targets()), dtype="float64")
    if y.shape != (len(windows), HORIZON):
        raise ValueError(f"{model.name} returned {y.shape}, expected {(len(windows), HORIZON)}")
    created_at = datetime.now(UTC)
    cols = ["region", "window_date", "issue_utc", "data_cutoff_utc", "window_start_utc"]
    df = windows.rows[cols].loc[windows.rows.index.repeat(HORIZON)].reset_index(drop=True)
    df["step"] = np.tile(np.arange(HORIZON), len(windows))
    df["target_start_utc"] = df["window_start_utc"] + pd.to_timedelta(df["step"], unit="h")
    df["local_hour"] = 0
    for name, part in df.groupby("region"):
        df.loc[part.index, "local_hour"] = part["target_start_utc"].dt.tz_convert(REGIONS[name].tz).dt.hour
    df = df.assign(
        run_id=run_id, model=model.name, feature_set=model.feature_set, weather=model.weather, data_label=data.label,
        data_version=data.version, scenario=scenario, adapt_method=adapt_method, adapt_days=adapt_days,
        y_pred_mw=y.ravel(), created_at=created_at,
    )  # fmt: skip
    return validate(df[list(SCHEMA)].astype(SCHEMA))


def validate(df: pd.DataFrame) -> pd.DataFrame:
    if list(df.columns) != list(SCHEMA):
        raise ValueError(f"prediction columns must be exactly {list(SCHEMA)}")
    if df.isna().any(axis=None):
        raise ValueError(f"predictions contain missing values in {list(df.columns[df.isna().any()])}")
    if df.duplicated(KEYS).any():
        raise ValueError("duplicate forecasts for one hour")
    return df


def published_ahead(df: pd.DataFrame) -> pd.Series:
    """True where the whole window was forecast before its first hour began. Backtests are always False."""
    return df["created_at"] < df["target_start_utc"] - pd.to_timedelta(df["step"], unit="h")


def write(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    validate(df).to_parquet(path, index=False)
    return path


def read(path: Path) -> pd.DataFrame:
    return validate(pd.read_parquet(path).astype(SCHEMA))
