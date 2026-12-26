"""The two simple baselines. Each looks back in steps until it finds demand already published at issue time."""

import numpy as np

from clockbreak.forecaster import Forecaster
from clockbreak.windows import MAX_LAG_DAYS


class _SameHour(Forecaster):
    step: int

    def fit(self, train, tune):
        pass

    def predict(self, windows):
        out = windows.lagged(self.step)
        for days in range(2 * self.step, MAX_LAG_DAYS + 1, self.step):
            if not np.isnan(out).any():
                break
            out = np.where(np.isnan(out), windows.lagged(days), out)
        return out


class SameHourYesterday(_SameHour):
    """Really "same clock hour, latest published day": BC's yesterday is never out in time."""

    name, step = "same-hour-yesterday", 1


class SameHourLastWeek(_SameHour):
    name, step = "same-hour-last-week", 7
