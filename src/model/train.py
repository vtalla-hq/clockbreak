"""OWNER BUILDS. Steps 3 and 4 of docs/OWNER_TASK.md."""

from pathlib import Path

from torch import nn
from torch.utils.data import DataLoader

from . import TODO


def train(net: nn.Module, loader: DataLoader, epochs: int, lr: float = 1e-3, checkpoint: Path | None = None) -> list:
    """Train `net` in place and return the mean loss of every epoch from epoch 0.

    With `checkpoint`, save everything needed to continue after each epoch. If the file already exists, load it
    and carry on until `epochs` in total. Stopping and resuming must give the same weights as never stopping, so
    whatever decides the batch order in a given epoch must not depend on when the process started.
    """
    raise NotImplementedError(TODO)
