"""Amazon's Chronos-3-mini, used as published with no training here.

Licence: Apache-2.0, read from the model card at this revision on 2026-12-26. Its card gives a training cutoff of
15 January 2025, so only November 2025 and 2026 are certainly unseen by it.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch

from clockbreak.features import REGION_FLAGS
from clockbreak.forecaster import Forecaster
from clockbreak.windows import HORIZON

from .common import log_fit

REPO, REVISION = "amazon/chronos-3-mini", "beab35ff4ac40b6a0c1c814cc2911c87af64cc2f"


class ChronosZeroShot(Forecaster):
    """Gets the feature set as inputs known in advance."""

    name = "chronos-3-mini"
    covariates = True

    def __init__(self, feature_set="clock", weather="none", seed=0, pipeline=None):
        super().__init__(feature_set, weather, seed)
        self._pipeline = pipeline

    def fit(self, train, tune):
        log_fit({"repo": REPO, "revision": REVISION, "covariates": self.covariates}, [])

    @property
    def pipeline(self):
        if self._pipeline is None:
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            from chronos import Chronos3Pipeline

            torch.set_num_threads(4)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._pipeline = Chronos3Pipeline.from_pretrained(
                REPO, revision=REVISION, device_map=device, dtype=torch.float32
            )
        return self._pipeline

    def _input(self, windows, i, gap):
        mw, past = windows.history(i)
        if not self.covariates:
            return {"target": mw}
        # Features of the unpublished hours between history and target aren't offered by WindowSet: leave them missing.
        ahead = np.concatenate([np.full((gap, past.shape[1]), np.nan, "float32"), windows.future_x(i)])
        use = [k for k, name in enumerate(windows.feature_names) if name not in REGION_FLAGS]  # constant per series
        return {
            "target": mw,
            "past_covariates": {windows.feature_names[k]: past[:, k] for k in use},
            "future_covariates": {windows.feature_names[k]: ahead[:, k] for k in use},
        }

    def predict(self, windows):
        out = np.empty((len(windows), HORIZON))
        gaps = (windows.rows["start"] - windows.rows["known_end"]).to_numpy()
        for gap in np.unique(gaps):  # hours between the last published one and local midnight, fixed per region
            rows = np.flatnonzero(gaps == gap)
            _, median = self.pipeline.predict_quantiles(
                [self._input(windows, i, gap) for i in rows],
                prediction_length=int(gap) + HORIZON,
                quantile_levels=[0.5],
                batch_size=256,
                # The default (True) lets windows in one batch read each other, and a later window's history
                # holds an earlier window's answer.
                cross_learning=False,
            )
            out[rows] = np.stack([m[0, gap:].float().cpu().numpy() for m in median])
        return out

    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        about = {"feature_set": self.feature_set, "weather": self.weather, "seed": self.seed}
        (Path(folder) / "model.json").write_text(json.dumps(about))

    @classmethod
    def load(cls, folder):
        return cls(**json.loads((Path(folder) / "model.json").read_text()))


class ChronosHistoryOnly(ChronosZeroShot):
    """Sees past demand and nothing else: no clock, no sun."""

    name = "chronos-3-mini-history-only"
    covariates = False
