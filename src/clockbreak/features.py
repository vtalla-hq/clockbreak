"""Inputs known in advance for any hour: the wall clock, and optionally the sun and UTC."""

from functools import cache

import holidays
import numpy as np
import pandas as pd

from .config import REGIONS

FEATURE_SETS = ("clock", "clock_sun")
# "actual_optimistic" hands models the weather that really happened, which no real forecast has.
WEATHER_MODES = ("none", "actual_optimistic")

CLOCK = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday", "doy_sin", "doy_cos"]
REGION_FLAGS = [f"is_{r}" for r in REGIONS]
SUN = ["sun_elevation", "sun_rising", "utc_sin", "utc_cos"]


def solar_elevation(hour_start_utc: pd.DatetimeIndex, lat: float, lon: float, minutes: float = 30) -> np.ndarray:
    """Sun's height in degrees, `minutes` into each hour (NOAA's short formula, no refraction)."""
    t = hour_start_utc + pd.Timedelta(minutes=minutes)
    clock = np.asarray(t.hour + t.minute / 60, dtype=float)
    g = 2 * np.pi / 365.25 * (np.asarray(t.day_of_year, dtype=float) - 1 + (clock - 12) / 24)
    eq_time = 229.18 * (
        0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g)
    )
    decl = (
        0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
        - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
        - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    )  # fmt: skip
    hour_angle = np.radians((clock * 60 + eq_time + 4 * lon) / 4 - 180)
    phi = np.radians(lat)
    sin_elev = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle)
    return np.degrees(np.arcsin(np.clip(sin_elev, -1, 1)))


@cache
def _holidays(province: str):
    return holidays.CA(subdiv=province, years=range(2000, 2031))


def feature_names(feature_set: str, weather: str) -> list[str]:
    if feature_set not in FEATURE_SETS or weather not in WEATHER_MODES:
        raise ValueError(f"unknown feature set {feature_set!r} or weather mode {weather!r}")
    sun = SUN if feature_set == "clock_sun" else []
    return CLOCK + REGION_FLAGS + sun + (["temp_c"] if weather != "none" else [])


def known_features(name: str, hours: pd.DatetimeIndex, tz, feature_set, weather, temp: pd.Series) -> np.ndarray:
    """(len(hours), n_features) float32, columns as in feature_names. Only temp_c can be NaN."""
    region, local = REGIONS[name], hours.tz_convert(tz)

    def wave(values, period):
        angle = 2 * np.pi * np.asarray(values, dtype=float) / period
        return np.sin(angle), np.cos(angle)

    hol = _holidays(region.holidays)
    days, inverse = np.unique(local.tz_localize(None).normalize(), return_inverse=True)
    is_holiday = np.array([pd.Timestamp(d).date() in hol for d in days], dtype=float)[inverse]
    dow = np.asarray(local.day_of_week)
    cols = [*wave(local.hour, 24), *wave(dow, 7), dow >= 5, is_holiday, *wave(local.day_of_year, 365.25)]
    cols += [np.full(len(hours), r == name) for r in REGIONS]
    if feature_set == "clock_sun":
        start, end = (solar_elevation(hours, region.lat, region.lon, m) for m in (0, 60))
        cols += [solar_elevation(hours, region.lat, region.lon) / 90, (end - start) / 15, *wave(hours.hour, 24)]
    if weather != "none":
        cols.append(temp.reindex(hours).to_numpy())
    x = np.column_stack(cols).astype("float32")
    assert x.shape[1] == len(feature_names(feature_set, weather))
    return x
