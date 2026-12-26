"""Fixed choices. Changing one changes every result, so docs/CONTRACT.md must change with it."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Region:
    tz: str
    lat: float
    lon: float
    holidays: str  # province code for the holidays package
    weather: str  # region name in weather.parquet
    lag_hours: int  # an hour's demand is usable this long after the hour ends


# Lags are cautious round numbers from one download (2026-12-26 08:37 UTC); evidence in docs/CONTRACT.md.
REGIONS = {
    "BC": Region("America/Vancouver", 49.25, -123.10, "BC", "BC", 48),
    "AB": Region("America/Edmonton", 52.27, -113.81, "AB", "AB", 2),
    "ON_EX_NW": Region("America/Toronto", 43.65, -79.38, "ON", "ON", 24),
}

HORIZON = 24  # hours forecast per window, starting at local midnight
ISSUE_LEAD_HOURS = 6  # forecasts are issued this long before the window starts
HISTORY_HOURS = 14 * 24  # demand history given to sequence models

TRAIN_START = date(2007, 1, 1)
TRAIN_END = date(2025, 12, 31)
TUNE_START = date(2026, 1, 1)
TUNE_END = date(2026, 10, 31)
SEAL_DATE = date(2026, 11, 1)  # local date from which demand stays hidden without --unseal
