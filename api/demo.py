"""Build a SYNTHETIC record to look at: invented demand AND a simulated clock.

    uv run python -m api.demo data/demo-record

It runs the real daily job once per evening for the last DAYS days, with the clock set to that evening. So its commit
times are simulated and prove nothing. Real records never pass through here: this file only ever makes its own data.
"""

import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import mlflow
import pandas as pd

from clockbreak.data import load_demand
from clockbreak.synthetic import write_synthetic

from . import daily
from . import record as rec

DAYS = 10
RUN_AT = pd.Timedelta(hours=1, minutes=17)  # UTC, when infra/daily.sh is meant to run


class at:
    """Set the job's clock."""

    def __init__(self, moment: pd.Timestamp):
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return moment.to_pydatetime()

        self._patches = [patch.object(rec, "now", lambda: moment), patch("clockbreak.predictions.datetime", Clock)]

    def __enter__(self):
        for p in self._patches:
            p.start()

    def __exit__(self, *_):
        for p in self._patches:
            p.stop()


def build(out: Path, today: pd.Timestamp, days: int = DAYS) -> Path:
    """The last forecast is for `today`; the days before are scored as far as the data lags allow."""
    today = today.tz_localize(None).normalize()
    rec.open_record(out)
    if (out / "forecasts").exists():
        raise SystemExit(f"{out} already holds a record")
    with tempfile.TemporaryDirectory() as tmp:
        data = load_demand(write_synthetic(tmp, end=str((today + pd.Timedelta(days=2)).date())), unseal=True)
    for evening in pd.date_range(today - pd.Timedelta(days=days - 1), today, tz="UTC"):
        with at(evening + RUN_AT):
            daily.forecast(out, data)
            daily.score(out, data)
    for period in ("nov-2025", "nov-2026"):
        daily.compare(out, data, period)
    return out


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    os.environ.setdefault("GIT_AUTHOR_NAME", "synthetic demo")
    os.environ.setdefault("GIT_AUTHOR_EMAIL", "demo@example.invalid")
    os.environ.setdefault("GIT_COMMITTER_NAME", "synthetic demo")
    os.environ.setdefault("GIT_COMMITTER_EMAIL", "demo@example.invalid")
    out = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # keep demo runs out of the project's MLflow
        os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(Path(tmp) / 'demo.db').as_posix()}"
        mlflow.create_experiment("clockbreak", (Path(tmp) / "artifacts").as_uri())
        build(out, pd.Timestamp.now(daily.FIRST_REGION_TZ))
    print(f"synthetic record in {out}")


if __name__ == "__main__":
    main()
