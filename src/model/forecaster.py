"""OWNER BUILDS. Step 5 of docs/OWNER_TASK.md."""

from clockbreak.forecaster import Forecaster

from . import TODO


class ScratchForecaster(Forecaster):
    """Connects DemandDataset, DemandNet and train() to the scoring harness. Also write save() and load()."""

    name = "scratch-net"

    def __init__(self, feature_set="clock", weather="none", seed=0, epochs: int = 20):
        super().__init__(feature_set, weather, seed)
        self.epochs = epochs

    def fit(self, train, tune):
        raise NotImplementedError(TODO)

    def predict(self, windows):
        raise NotImplementedError(TODO)
