"""Forecast windows as tensors."""

import numpy as np
import torch
from torch.utils.data import Dataset

from clockbreak.windows import WindowSet


def fill_gaps(mw: np.ndarray) -> np.ndarray:
    """(n, 336) MW with gaps -> without. A missing hour takes the mean of the same place in the window's other 13
    days, or the window's mean if all 14 are missing. A window only ever uses its own history: a rule that looked at
    other windows, or past the end of this one, could bring in demand that wasn't published yet."""
    days = mw.reshape(len(mw), -1, 24)
    seen = ~np.isnan(days)
    if not seen.any(axis=(1, 2)).all():
        raise ValueError("a window has no published demand in its whole history")
    total, count = np.where(seen, days, 0).sum(1, keepdims=True), seen.sum(1, keepdims=True)
    overall = total.sum(2, keepdims=True) / count.sum(2, keepdims=True)
    typical = np.where(count > 0, total / np.maximum(count, 1), overall)
    return np.where(seen, days, typical).reshape(mw.shape)


class DemandDataset(Dataset):
    """Turns a WindowSet into tensors.

    Item i is a dict of float32 tensors, F = len(windows.feature_names):
      history  (336, F + 1)  scaled past demand in column 0, then the features of those hours
      future   (24, F)       features of the hours to forecast
      target   (24,)         scaled demand; left out when the windows hide their targets
    `scale` maps region -> (mean, std) in MW, worked out from TRAINING windows only.
    No item contains NaN: fill_gaps() fills past demand, anything else missing is an error.
    """

    def __init__(self, windows: WindowSet, scale: dict[str, tuple[float, float]]):
        every = range(len(windows))
        mean, std = np.array([scale[r] for r in windows.rows["region"]]).T[:, :, None]
        mw, x = map(np.stack, zip(*(windows.history(i) for i in every), strict=True))
        past = (fill_gaps(mw) - mean) / std
        self.tensors = {
            "history": np.concatenate([past[:, :, None].astype("float32"), x], axis=2),
            "future": np.stack([windows.future_x(i) for i in every]),
        }
        try:
            self.tensors["target"] = ((windows.targets() - mean) / std).astype("float32")
        except RuntimeError:  # hidden while predicting
            pass
        for name, values in self.tensors.items():
            if not np.isfinite(values).all():
                raise ValueError(f"{name} has missing values; train on windows.complete()")
            self.tensors[name] = torch.from_numpy(values)

    def __len__(self):
        return len(self.tensors["history"])

    def __getitem__(self, i):
        return {name: values[i] for name, values in self.tensors.items()}
