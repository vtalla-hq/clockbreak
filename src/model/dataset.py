"""OWNER BUILDS. Step 1 of docs/OWNER_TASK.md."""

from torch.utils.data import Dataset

from clockbreak.windows import WindowSet

from . import TODO


class DemandDataset(Dataset):
    """Turns a WindowSet into tensors.

    Item i is a dict of float32 tensors, F = len(windows.feature_names):
      history  (336, F + 1)  scaled past demand in column 0, then the features of those hours
      future   (24, F)       features of the hours to forecast
      target   (24,)         scaled demand; left out when the windows hide their targets
    `scale` maps region -> (mean, std) in MW, worked out from TRAINING windows only.
    No item may contain NaN: decide how to fill gaps in the history and write down why.
    """

    def __init__(self, windows: WindowSet, scale: dict[str, tuple[float, float]]):
        raise NotImplementedError(TODO)
