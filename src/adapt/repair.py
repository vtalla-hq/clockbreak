"""Five ways to repair a forecaster after a clock change, given a few days of new data.

none                    keep forecasting with the old model
retrain                 train again from scratch on the old training data plus the new days
fine_tune_last_layer    neural models only: keep everything but the output layer, train that on the new days
shift_clock             no training: feed the model the clock time the old rule would have shown
reweight_recent         retrain, with the new days repeated until they are RECENT_SHARE of the training data

The settings below were fixed before any result was seen and are not tuned.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
import torch
from torch import nn

from clockbreak.forecaster import Forecaster
from clockbreak.windows import WindowSet

METHODS = ("none", "retrain", "fine_tune_last_layer", "shift_clock", "reweight_recent")
NEEDS_DATA = ("retrain", "fine_tune_last_layer", "reweight_recent")
DAYS = (3, 7, 14, 28)
RECENT_SHARE = 0.10
TUNE_STEPS, TUNE_LR = 100, 1e-3


class NotApplicable(TypeError):
    """This repair makes no sense for this kind of model."""


@runtime_checkable
class LastLayerTunable(Protocol):
    """What a neural Forecaster adds so its last layer can be tuned. Works after fit() or load()."""

    net: nn.Module

    def last_layer(self) -> nn.Module:
        """The output layer inside `net`."""

    def loss(self, windows: WindowSet) -> torch.Tensor:
        """The training loss on all of `windows`, as one number with gradients, in the units used for training."""


@dataclass(frozen=True)
class Repaired:
    model: Forecaster
    old_clock: bool = False  # build this model's windows with feature_tz set to the old rule


def fine_tune_last_layer(model: LastLayerTunable, windows: WindowSet, steps=TUNE_STEPS, lr=TUNE_LR):
    """A tuned copy; `model` itself is left alone."""
    model = copy.deepcopy(model)
    trainable = {name: p.requires_grad for name, p in model.net.named_parameters()}
    model.net.requires_grad_(False)
    model.last_layer().requires_grad_(True)
    model.net.eval()  # with this little data, dropout noise and moving batch averages would do harm
    optimiser = torch.optim.Adam(model.last_layer().parameters(), lr=lr)
    for _ in range(steps):
        optimiser.zero_grad()
        model.loss(windows).backward()
        optimiser.step()
    for name, p in model.net.named_parameters():
        p.requires_grad_(trainable[name])
    return model


def repeat_recent(windows: WindowSet, is_new: np.ndarray, share: float = RECENT_SHARE) -> WindowSet:
    """Repeat the new windows so they make up about `share` of the total. Works for any model, unlike weights."""
    n_new = int(is_new.sum())
    times = max(1, round(share / (1 - share) * (len(windows) - n_new) / n_new))
    rows = pd.concat([windows.rows[~is_new]] + [windows.rows[is_new]] * times, ignore_index=True)
    return replace(windows, rows=rows)


def repair(
    method: str,
    base: Forecaster,
    make_model: Callable[[], Forecaster],
    windows: WindowSet,
    tune: WindowSet | None,
    is_new: np.ndarray,
) -> Repaired:
    """`windows` holds the old training windows and the new days, all published by now; `is_new` marks the latter.

    `tune` must be the same set `base` was fitted with. It predates the change: holding out some of three new days
    would leave nothing to learn from. So early stopping still judges by the old world.
    """
    is_new = np.asarray(is_new, dtype=bool)
    if len(is_new) != len(windows):
        raise ValueError(f"is_new has {len(is_new)} entries for {len(windows)} windows")
    if method in NEEDS_DATA and not is_new.any():
        raise ValueError(f"{method} needs at least one new window")
    if method == "none":
        return Repaired(base)
    if method == "shift_clock":
        return Repaired(base, old_clock=True)
    if method == "fine_tune_last_layer":
        if not isinstance(base, LastLayerTunable):
            raise NotApplicable(f"{base.name} has no last layer to tune (see adapt.repair.LastLayerTunable)")
        return Repaired(fine_tune_last_layer(base, windows.subset(is_new)))
    if method in ("retrain", "reweight_recent"):
        model = make_model()
        model.fit(windows if method == "retrain" else repeat_recent(windows, is_new), tune)
        return Repaired(model)
    raise ValueError(f"unknown repair {method!r}; choose from {METHODS}")
