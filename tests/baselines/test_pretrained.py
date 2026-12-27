"""Checks the wrapper with a tiny Chronos-3 of random weights, so nothing is downloaded. The published weights get
the same leak check in every scoring run."""

import numpy as np
import pytest
import torch

pytest.importorskip("chronos", reason="needs uv sync --group baselines")
from chronos import Chronos3Pipeline
from chronos.chronos3.config import Chronos3Config
from chronos.chronos3.model import Chronos3Model

from baselines.pretrained import ChronosHistoryOnly, ChronosZeroShot
from clockbreak.leakage import LeakError, check_forecaster
from clockbreak.windows import build_windows


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    sizes = {"input_patch_size": 16, "input_patch_stride": 16, "output_patch_size": 16, "max_output_patches": 64}
    config = Chronos3Config(
        d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4,
        chronos_config={"context_length": 4096, "quantiles": [k / 10 for k in range(1, 10)], **sizes},
    )  # fmt: skip
    return Chronos3Pipeline(Chronos3Model(config).eval())


def ahead(data, feature_set="clock"):
    return build_windows(data, "2025-10-30", "2025-11-05", feature_set=feature_set)


@pytest.mark.parametrize(
    ("cls", "feature_set"),
    [(ChronosZeroShot, "clock"), (ChronosZeroShot, "clock_sun"), (ChronosHistoryOnly, "clock")],
)
def test_no_leak_and_every_row_stands_alone(data, tiny, cls, feature_set):
    model, windows = cls(feature_set, pipeline=tiny), ahead(data, feature_set)
    assert check_forecaster(model, data, windows) == 9
    together = model.predict(windows)
    assert together.shape == (len(windows), 24) and np.isfinite(together).all()
    # The leak check asks for one window at a time, so it can't see windows in one batch reading each other.
    alone = [model.predict(windows.subset(np.arange(len(windows)) == i))[0] for i in range(len(windows))]
    np.testing.assert_allclose(together, alone, rtol=1e-4)
    np.testing.assert_array_equal(model.predict(windows), together)


def test_the_library_default_would_mix_windows(data, tiny):
    """Why predict() passes cross_learning=False. If this fails, the test above can't catch the mistake either."""
    model, windows = ChronosHistoryOnly(pipeline=tiny), ahead(data)
    inputs = [model._input(windows, i, 0) for i in range(5)]
    batch = tiny.predict(inputs, prediction_length=24)[0]
    single = tiny.predict(inputs[:1], prediction_length=24)[0]
    assert not torch.allclose(batch, single, rtol=1e-4)


def test_leak_check_would_catch_the_answer_in_the_history(data, tiny, monkeypatch):
    def cheating(self, windows, i, gap):
        r = windows.rows.iloc[i]
        return {"target": windows._series[r["region"]].load[r["start"] - 300 : r["start"] + 24].astype("float32")}

    monkeypatch.setattr(ChronosHistoryOnly, "_input", cheating)
    with pytest.raises(LeakError):
        check_forecaster(ChronosHistoryOnly(pipeline=tiny), data, ahead(data))


def test_inputs_change_the_forecast_only_when_given(data, tiny):
    clock, sun = (ChronosZeroShot(fs, pipeline=tiny).predict(ahead(data, fs)) for fs in ("clock", "clock_sun"))
    assert not np.allclose(clock, sun, rtol=1e-6)


def test_save_and_load(tmp_path):
    ChronosZeroShot("clock_sun").save(tmp_path)
    assert ChronosZeroShot.load(tmp_path).feature_set == "clock_sun"
