"""OWNER BUILDS. Step 2 of docs/OWNER_TASK.md."""

import torch
from torch import nn

from . import TODO


class DemandNet(nn.Module):
    """An LSTM or a temporal CNN, your choice."""

    def __init__(self, n_features: int, hidden: int = 64):
        super().__init__()
        raise NotImplementedError(TODO)

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        """(B, 336, n_features + 1) and (B, 24, n_features) -> (B, 24) scaled demand."""
        raise NotImplementedError(TODO)
