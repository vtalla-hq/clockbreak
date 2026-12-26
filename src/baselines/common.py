"""Small helpers shared by the trained models in baselines/ and transformer/."""

import json

import mlflow
import numpy as np
import pandas as pd

from clockbreak.windows import WindowSet

HOLDOUT_DAYS = 365  # a whole year, so early stopping sees every season


def early_stopping_split(train: WindowSet, tune: WindowSet | None) -> tuple[WindowSet, WindowSet]:
    """`--period tune` passes no tune set because those days are being scored; use the last training year then."""
    if tune is not None and len(tune):
        return train, tune
    dates = train.rows["window_date"]
    days = min(HOLDOUT_DAYS, (dates.max() - dates.min()).days // 4)
    late = dates > dates.max() - pd.Timedelta(days=days)
    return train.subset(~late), train.subset(late)


def levels(windows: WindowSet) -> np.ndarray:
    """(n,) mean MW over each window's published history. Models learn demand relative to this, so three regions
    of different size can share one model and slow growth doesn't push inputs outside the training range."""
    out = np.array([np.nanmean(windows.history(i)[0]) for i in range(len(windows))], dtype="float64")
    if np.isnan(out).any():
        raise ValueError("a window has no published demand in its whole history")
    return out


def log_fit(settings: dict, curve: list[float]) -> None:
    """Settings and the validation curve go on the harness's MLflow run when there is one."""
    if mlflow.active_run():
        mlflow.log_param("settings", json.dumps(settings, sort_keys=True))
        for step, value in enumerate(curve):
            mlflow.log_metric("validation_error", value, step=step)
