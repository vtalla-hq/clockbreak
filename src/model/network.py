"""A temporal CNN: it reads all 336 hours at once, so it trains much faster than an LSTM stepping through them."""

import torch
from torch import nn
from torch.nn import functional

from clockbreak.config import HORIZON

WEEK = 7 * 24
KERNEL = 3
DILATIONS = (1, 2, 4, 8, 16, 32, 64, 128)
# Each layer adds (KERNEL - 1) * dilation hours: 1 + 2 * 255 = 511, so the last hour's state sees all 14 days.
RECEPTIVE_FIELD = 1 + (KERNEL - 1) * sum(DILATIONS)


class DemandNet(nn.Module):
    """Dilated convolutions sum up the past in one vector; a small network joins it with each future hour's features.

    History ends a different number of hours before midnight in each region, and a clock change can fall inside it.
    The clock and region features of every past hour are what tell the network where it is. A forecast hour is known
    to it only by its features, never by its place in the window: otherwise feeding it the old clock (the shift_clock
    repair) would change only half of what it sees.
    """

    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.0):
        super().__init__()
        self.enter = nn.Linear(n_features + 1, hidden)
        self.convs = nn.ModuleList(nn.Conv1d(hidden, hidden, KERNEL, dilation=d) for d in DILATIONS)
        self.mix = nn.Sequential(
            nn.Linear(hidden + n_features, 4 * hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(4 * hidden, hidden), nn.ReLU(),
        )  # fmt: skip
        self.out = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        """(B, 336, n_features + 1) and (B, 24, n_features) -> (B, 24) scaled demand."""
        # Learn the distance from last week's mean: demand grew for 19 years, so its level drifts out of the
        # range seen in training.
        level = history[:, -WEEK:, 0].mean(1, keepdim=True)
        x = torch.cat((history[:, :, :1] - level[:, :, None], history[:, :, 1:]), 2)
        x = self.enter(x).transpose(1, 2)  # (B, hidden, 336)
        for conv, dilation in zip(self.convs, DILATIONS, strict=True):
            padded = functional.pad(x, ((KERNEL - 1) * dilation, 0))  # on the left only, so no hour sees later ones
            x = x + self.drop(functional.relu(conv(padded)))
        past = x[:, :, -1:].transpose(1, 2).expand(-1, HORIZON, -1)
        return level + self.out(self.mix(torch.cat((past, future), 2))).squeeze(-1)
