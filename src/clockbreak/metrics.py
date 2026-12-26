"""Scores and their uncertainty."""

import numpy as np
import pandas as pd

from .data import Demand

BLOCK_DAYS = 7
DRAWS = 2000


def score_rows(pred: pd.DataFrame, data: Demand) -> pd.DataFrame:
    """Predictions joined to actual demand, with ae (MW) and ape (percent).

    Dropped: hours without an actual, and the 24th step on a 23-hour spring day, which is the next day's midnight.
    """
    parts = []
    for name, p in pred.groupby("region"):
        load = data.load[name]
        parts.append(p.assign(y_mw=load.reindex(pd.DatetimeIndex(p["target_start_utc"])).to_numpy()))
    df = pd.concat(parts, ignore_index=True).dropna(subset="y_mw")
    df = df[~((df["step"] == 23) & (df["local_hour"] == 0))]
    ae = (df["y_pred_mw"] - df["y_mw"]).abs()
    return df.assign(ae=ae, ape=100 * ae / df["y_mw"])


def by_hour(scored: pd.DataFrame) -> pd.DataFrame:
    g = scored.groupby(["region", "local_hour"])
    return g.agg(mape=("ape", "mean"), mae=("ae", "mean"), n=("ae", "size")).reset_index()


def bootstrap_means(
    scored: pd.DataFrame, days: pd.DatetimeIndex, column="ape", block_days=BLOCK_DAYS, draws=DRAWS, seed=0
) -> np.ndarray:
    """`draws` resampled means of `column`, resampling runs of whole days (wrapping round the end).

    Same `days` and seed means the same resampled days, so subtracting two results is a paired comparison
    between models or regions.
    """
    n = len(days)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block_days))))
    picked = (starts[:, :, None] + np.arange(block_days)).reshape(draws, -1)[:, :n] % n
    per_day = scored.groupby("window_date")[column].agg(["sum", "count"]).reindex(days, fill_value=0)
    with np.errstate(invalid="ignore"):
        return per_day["sum"].to_numpy()[picked].sum(1) / per_day["count"].to_numpy()[picked].sum(1)


def interval(draws: np.ndarray, level=0.95) -> tuple[float, float]:
    lo, hi = np.nanquantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)
