"""The interface every model implements."""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .windows import WindowSet


class Forecaster(ABC):
    """The harness builds one with (feature_set, weather, seed), then calls fit once and predict once or more."""

    name: str

    def __init__(self, feature_set: str = "clock", weather: str = "none", seed: int = 0):
        self.feature_set, self.weather, self.seed = feature_set, weather, seed

    @abstractmethod
    def fit(self, train: WindowSet, tune: WindowSet | None) -> None:
        """`tune` is for early stopping. When it is None, hold out the end of `train` if you need one."""

    @abstractmethod
    def predict(self, windows: WindowSet) -> np.ndarray:
        """(len(windows), 24) MW with no NaN. A row must not depend on which other rows are present."""

    def save(self, folder: Path) -> None:
        raise NotImplementedError(f"{type(self).__name__} cannot be saved yet")

    @classmethod
    def load(cls, folder: Path) -> "Forecaster":
        raise NotImplementedError(f"{cls.__name__} cannot be loaded yet")
