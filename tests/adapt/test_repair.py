from datetime import date

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from adapt import repair
from adapt.reference import TinyNet
from adapt.simulate import clocks, skip_fall_back
from clockbreak.config import HORIZON
from clockbreak.forecaster import Forecaster
from clockbreak.leakage import check_forecaster
from clockbreak.windows import build_windows


class Linear(Forecaster):
    """demand / 10,000 = output(first(last week's demand / 10,000)). Small enough to know the right answer."""

    name = "linear"

    def fit(self, train, tune):
        self.net = nn.Sequential(nn.Linear(1, 1, bias=False), nn.Dropout(0.5), nn.Linear(1, 1, bias=False))
        for p in self.net.parameters():
            nn.init.ones_(p)

    def last_layer(self):
        return self.net[-1]

    def _out(self, windows):
        x = np.nan_to_num(windows.lagged(7).ravel()) / 1e4
        return self.net(torch.tensor(x[:, None], dtype=torch.float32))[:, 0]

    def loss(self, windows):
        y = torch.tensor(windows.targets().ravel() / 1.25e4, dtype=torch.float32)  # so the best weight is about 0.8
        return nn.functional.mse_loss(self._out(windows), y)

    def predict(self, windows):
        self.net.eval()
        return self._out(windows).detach().double().numpy().reshape(-1, HORIZON) * 1e4


class Recorder(Forecaster):
    name = "recorder"

    def fit(self, train, tune):
        self.seen, self.tune = train.rows["window_date"], tune

    def predict(self, windows):
        return np.ones((len(windows), HORIZON))


@pytest.fixture(scope="module")
def windows(data):
    w = build_windows(data, "2025-09-01", "2025-11-09")
    return w, (w.rows["window_date"] > pd.Timestamp("2025-11-02")).to_numpy()


def test_only_the_last_layer_moves_and_the_old_model_survives(windows):
    w, new = windows
    base = Linear()
    base.fit(w, None)
    assert isinstance(base, repair.LastLayerTunable)
    done = repair.repair("fine_tune_last_layer", base, Linear, w, None, new)
    assert done.model.net[0].weight.item() == 1 and base.net[-1].weight.item() == 1
    start, end = base.loss(w.subset(new)).item(), done.model.loss(w.subset(new)).item()
    assert done.model.net[-1].weight.item() < 0.95 and end < start
    assert all(p.requires_grad for p in done.model.net.parameters())


def test_trees_have_no_last_layer(windows):
    w, new = windows
    with pytest.raises(repair.NotApplicable):
        repair.repair("fine_tune_last_layer", Recorder(), Recorder, w, None, new)


def test_retrain_gets_old_and_new_days_and_reweight_repeats_the_new(windows):
    w, new = windows
    tune = w.subset(~new)
    plain = repair.repair("retrain", Recorder(), Recorder, w, tune, new).model
    assert len(plain.seen) == len(w) and plain.tune is tune
    heavy = repair.repair("reweight_recent", Recorder(), Recorder, w, tune, new).model.seen
    late = heavy > pd.Timestamp("2025-11-02")
    assert (~late).sum() == (~new).sum()
    assert late.mean() == pytest.approx(repair.RECENT_SHARE, abs=0.05)


def test_repeated_windows_keep_their_targets(windows):
    w, new = windows
    few = new & (np.cumsum(new) <= 1)
    out = repair.repeat_recent(w.subset(~new | few), few[~new | few])
    np.testing.assert_array_equal(out.targets()[-1], w.targets()[few][0])
    assert len(out) > (~new).sum() + 10


def test_repairs_that_need_data_refuse_none(windows):
    w, new = windows
    for method in repair.NEEDS_DATA:
        with pytest.raises(ValueError, match="at least one new window"):
            repair.repair(method, Recorder(), Recorder, w, None, np.zeros(len(w), bool))
    with pytest.raises(ValueError, match="unknown repair"):
        repair.repair("magic", Recorder(), Recorder, w, None, new)


@pytest.fixture(scope="module")
def winter(data):
    sim = skip_fall_back(data, date(2025, 11, 2))
    with clocks(sim.zones):
        w = build_windows(sim.data, "2025-06-01", "2025-11-16", published_by=pd.Timestamp("2025-12-04", tz="UTC"))
        yield sim, w.complete()


@pytest.mark.parametrize("method", repair.METHODS)
def test_every_repair_passes_the_leak_check(winter, method):
    sim, w = winter
    new = (w.rows["window_date"] > pd.Timestamp("2025-11-02")).to_numpy()
    base = TinyNet()
    base.fit(w.subset(~new), None)
    done = repair.repair(method, base, TinyNet, w, None, new)
    tz = sim.old_rule if done.old_clock else None
    target = build_windows(sim.data, "2025-12-04", "2025-12-10", feature_tz=tz)
    assert check_forecaster(done.model, sim.data, target, feature_tz=tz) == 9


def test_lightgbm_can_be_retrained_through_the_interface(winter):
    lgb = pytest.importorskip("lightgbm", reason="uv sync --group baselines")

    class Trees(Forecaster):
        name = "small-trees"

        def fit(self, train, tune):
            self.booster = lgb.LGBMRegressor(n_estimators=30, n_jobs=2, verbose=-1).fit(
                train.tabular(), train.targets().ravel()
            )

        def predict(self, windows):
            return self.booster.predict(windows.tabular()).reshape(-1, HORIZON)

    sim, w = winter
    new = (w.rows["window_date"] > pd.Timestamp("2025-11-02")).to_numpy()
    base = Trees()
    base.fit(w.subset(~new), None)
    target = build_windows(sim.data, "2025-12-04", "2025-12-10")
    done = repair.repair("reweight_recent", base, Trees, w, None, new)
    assert not np.allclose(done.model.predict(target), base.predict(target))
