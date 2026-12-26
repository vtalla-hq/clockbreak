"""SYNTHETIC demand in Project A's staged format, for CI and for work before real data exists.

Invented numbers. Part of demand follows the wall clock and part follows the sun, so the 2026 clock change
matters here by construction. Nothing measured on this data says anything about the real provinces.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import REGIONS
from .features import solar_elevation

_BASE_MW = {"BC": 7000, "AB": 10000, "ON_EX_NW": 15000}


def write_synthetic(out: str | Path, start="2024-01-01", end="2026-12-20", seed=0) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    hours = pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")
    naive = hours.tz_localize(None).astype("datetime64[us]")
    fetched = naive[-1] + pd.Timedelta(hours=2)
    loads, weather = [], []

    def add(region, mw, label, fetched_at=fetched):
        loads.append(
            pd.DataFrame(
                {
                    "source": "synthetic",
                    "region": region,
                    "hour_start_utc": naive,
                    "local_label": label,
                    "load_mw": mw,
                    "fetched_at_utc": fetched_at,
                    "raw_path": "synthetic",
                    "raw_sha256": "synthetic",
                }
            )
        )

    for name, r in REGIONS.items():
        local = hours.tz_convert(r.tz)
        h, doy = local.hour.to_numpy(), local.day_of_year.to_numpy()
        noise = np.zeros(len(hours))
        shocks = rng.normal(0, 0.004, len(hours))
        for i in range(1, len(hours)):  # neighbouring hours are related, as in real demand
            noise[i] = 0.95 * noise[i - 1] + shocks[i]
        temp = 9 - 13 * np.cos(2 * np.pi * (doy - 20) / 365) + 4 * np.sin(2 * np.pi * (h - 9) / 24) + 150 * noise
        habit = 0.10 * np.exp(-((h - 18) ** 2) / 8) + 0.06 * np.exp(-((h - 8) ** 2) / 5) - 0.12 * (h < 6)
        dark = 0.05 * (solar_elevation(hours, r.lat, r.lon) < 0)
        weekend = -0.05 * (local.day_of_week.to_numpy() >= 5)
        heating = 0.006 * np.clip(15 - temp, 0, None)
        mw = _BASE_MW[name] * (1 + habit + dark + weekend + heating + noise)
        label = local.strftime("%Y-%m-%d %H:%M")
        if name == "ON_EX_NW":
            add("ON", mw + 500, label)
            add("ON_NORTHWEST", np.full(len(hours), 500.0), label)
        else:
            add(name, mw * 1.5, label, fetched - pd.Timedelta(days=1))  # an older version, later revised
            add(name, mw, label)
        for station in ("a", "b"):
            weather.append(
                pd.DataFrame(
                    {
                        "station": f"synthetic_{name}_{station}",
                        "climate_id": "synthetic",
                        "region": r.weather,
                        "hour_utc": naive,
                        "temp_c": temp + (1 if station == "a" else -1),
                        "dew_point_c": temp - 3,
                        "fetched_at_utc": fetched,
                        "raw_path": "synthetic",
                        "raw_sha256": "synthetic",
                    }
                )
            )
    pd.concat(loads, ignore_index=True).to_parquet(out / "load.parquet", index=False)
    pd.concat(weather, ignore_index=True).to_parquet(out / "weather.parquet", index=False)
    return out
