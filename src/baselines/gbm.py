"""LightGBM on one row per target hour. One model covers all regions."""

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from clockbreak.forecaster import Forecaster
from clockbreak.windows import HORIZON

from .common import early_stopping_split, levels, log_fit

LOADS = ["load_latest_same_hour", "load_7d", "load_14d", "load_mean_last_24h"]
# Chosen on January to October 2026 by baselines.run_models; one choice for both feature sets.
DEFAULTS = {"learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 100, "chunk": 200, "max_chunks": 15}
PATIENCE = 2  # chunks without improvement


def _table(windows, level) -> pd.DataFrame:
    x = windows.tabular()
    x[LOADS] = x[LOADS].div(np.repeat(level, HORIZON), axis=0)
    return x


class LightGBMForecaster(Forecaster):
    name = "lightgbm"

    def __init__(self, feature_set="clock", weather="none", seed=0, checkpoint_dir: Path | None = None, **settings):
        super().__init__(feature_set, weather, seed)
        if unknown := settings.keys() - DEFAULTS.keys():
            raise TypeError(f"unknown settings {sorted(unknown)}")
        self.settings = DEFAULTS | settings
        self.checkpoint_dir = checkpoint_dir and Path(checkpoint_dir)
        self.booster: lgb.Booster | None = None

    def fit(self, train, tune):
        """Trees are added in chunks and every chunk restarts from the saved text of the one before, whether or not
        the process stopped in between. That's what makes a resumed run equal an uninterrupted one."""
        train, valid = early_stopping_split(train, tune)
        (x, y), (vx, vy) = ((_table(w, lv), (w.targets() / lv[:, None]).ravel()) for w in (train, valid)
                            for lv in [levels(w)])  # fmt: skip
        folder = self.checkpoint_dir and self.checkpoint_dir / self._fingerprint(x, y, vx, vy)
        texts, curve = [], []
        if folder and (folder / "curve.json").exists():
            curve = json.loads((folder / "curve.json").read_text())
            texts = [(folder / f"{k}.txt").read_text() for k in range(len(curve))]

        s = self.settings
        data = lgb.Dataset(x, y, free_raw_data=False)
        while len(curve) < s["max_chunks"] and len(curve) - int(np.argmin(curve or [0])) <= PATIENCE:
            params = {
                "objective": "l1", "learning_rate": s["learning_rate"], "num_leaves": s["num_leaves"],
                "min_data_in_leaf": s["min_data_in_leaf"], "feature_fraction": 0.8, "bagging_fraction": 0.8,
                "bagging_freq": 1, "seed": 1000 * self.seed + len(curve), "deterministic": True,
                "force_row_wise": True, "num_threads": 4, "verbosity": -1,
            }  # fmt: skip
            previous = lgb.Booster(model_str=texts[-1]) if texts else None
            texts.append(lgb.train(params, data, s["chunk"], init_model=previous).model_to_string())
            curve.append(float(np.mean(np.abs(lgb.Booster(model_str=texts[-1]).predict(vx, num_threads=4) - vy))))
            if folder:
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{len(curve) - 1}.txt").write_text(texts[-1])
                (folder / "curve.json").write_text(json.dumps(curve))  # last, so a half-written chunk is redone
        self.curve = curve
        self.booster = lgb.Booster(model_str=texts[int(np.argmin(curve))])
        log_fit(s, curve)

    def _fingerprint(self, *arrays) -> str:
        """A checkpoint is only picked up by a run with the same data, settings and seed."""
        h = hashlib.sha256(json.dumps([self.settings, self.seed, self.feature_set, self.weather]).encode())
        for a in arrays:
            h.update(np.ascontiguousarray(a).tobytes())
        return f"lightgbm-{h.hexdigest()[:16]}"

    def predict(self, windows):
        level = levels(windows)
        return self.booster.predict(_table(windows, level), num_threads=4).reshape(-1, HORIZON) * level[:, None]

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "booster.txt").write_text(self.booster.model_to_string())
        about = {"feature_set": self.feature_set, "weather": self.weather, "seed": self.seed, **self.settings}
        (folder / "model.json").write_text(json.dumps(about))

    @classmethod
    def load(cls, folder):
        model = cls(**json.loads((Path(folder) / "model.json").read_text()))
        model.booster = lgb.Booster(model_str=(Path(folder) / "booster.txt").read_text())
        return model
