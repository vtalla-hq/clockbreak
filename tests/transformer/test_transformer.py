from dataclasses import replace

import numpy as np
import pytest
import torch

from clockbreak.leakage import LeakError, check_forecaster
from clockbreak.windows import HORIZON, build_windows
from transformer import forecaster
from transformer.forecaster import TransformerForecaster

SMALL = {"width": 16, "layers": 1, "epochs": 4, "batch": 32, "lr": 3e-3}


def build(data, first, last, feature_set="clock"):
    return build_windows(data, first, last, feature_set=feature_set).complete()


def fit(data, feature_set="clock", seed=0, **kwargs):
    model = TransformerForecaster(feature_set, seed=seed, **{"device": "cpu"} | SMALL | kwargs)
    model.fit(
        build(data, "2025-05-01", "2025-06-10", feature_set), build(data, "2025-07-01", "2025-07-07", feature_set)
    )
    return model


@pytest.fixture(scope="module")
def fitted(data):
    return {fs: fit(data, fs) for fs in ("clock", "clock_sun")}


@pytest.fixture(scope="module")
def ahead(data):
    return build_windows(data, "2025-10-30", "2025-11-05")  # spans a clock change


def test_it_learns_something(fitted):
    curve = fitted["clock"].curve
    assert len(curve) == 4 and curve[-1] < 0.8 * curve[0]


@pytest.mark.parametrize("feature_set", ["clock", "clock_sun"])
def test_does_not_leak(data, fitted, ahead, feature_set):
    assert check_forecaster(fitted[feature_set], data, ahead, per_region=7) == 21


def test_leak_check_would_catch_the_answer_reaching_the_network(data, fitted, ahead, monkeypatch):
    honest = TransformerForecaster._inputs

    def cheating(self, windows, level):
        tokens, place = honest(self, windows, level)
        for i, r in enumerate(windows.rows.itertuples()):
            answer = windows._series[r.region].load[r.start : r.start + HORIZON] / level[i] - 1
            tokens[i, -HORIZON:, 0] = torch.from_numpy(answer)
        return tokens, place

    monkeypatch.setattr(TransformerForecaster, "_inputs", cheating)
    with pytest.raises(LeakError):
        check_forecaster(fitted["clock"], data, ahead)


def test_same_seed_same_forecast_and_other_seed_differs(data, fitted, ahead):
    np.testing.assert_array_equal(fit(data).predict(ahead), fitted["clock"].predict(ahead))
    assert not np.allclose(fit(data, seed=1).predict(ahead), fitted["clock"].predict(ahead), rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU; the CPU version of this test always runs")
def test_same_seed_same_forecast_on_the_gpu(data, ahead):
    a, b = (fit(data, device="cuda").predict(ahead) for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_resume_equals_never_stopping(data, fitted, ahead, tmp_path, monkeypatch):
    real, saves = torch.save, []

    def dies_after_second_epoch(*a, **k):
        real(*a, **k)
        saves.append(1)

    def stop_in_third(self, *a):
        if len(saves) == 2:
            raise KeyboardInterrupt
        return run(self, *a)

    run = TransformerForecaster._run
    with monkeypatch.context() as m:
        m.setattr(forecaster.torch, "save", dies_after_second_epoch)
        m.setattr(TransformerForecaster, "_run", stop_in_third)
        with pytest.raises(KeyboardInterrupt):
            fit(data, checkpoint_dir=tmp_path)
    (path,) = tmp_path.glob("*.pt")
    assert torch.load(path, weights_only=True)["epoch"] == 2

    torch.manual_seed(999)  # a new process would not share the old random state
    runs = []
    monkeypatch.setattr(TransformerForecaster, "_run", lambda self, *a: runs.append(1) or run(self, *a))
    resumed = fit(data, checkpoint_dir=tmp_path)
    assert len(runs) == 2  # only epochs three and four were trained
    assert resumed.curve == fitted["clock"].curve
    np.testing.assert_array_equal(resumed.predict(ahead), fitted["clock"].predict(ahead))


def test_saved_model_matches_and_rows_stand_alone(data, fitted, tmp_path):
    model, ahead = fitted["clock_sun"], build_windows(data, "2025-10-30", "2025-11-05", feature_set="clock_sun")
    want = model.predict(ahead)
    model.save(tmp_path)
    np.testing.assert_array_equal(TransformerForecaster.load(tmp_path, device="cpu").predict(ahead), want)
    alone = [model.predict(ahead.subset(np.arange(len(ahead)) == i))[0] for i in range(len(ahead))]
    np.testing.assert_allclose(alone, want, rtol=1e-5)


def test_hooks_used_by_the_last_layer_repair(data, fitted):
    model, windows = fitted["clock"], build(data, "2025-07-01", "2025-07-03")
    model.loss(windows).backward()
    assert model.last_layer() is model.net.out and model.net.out.weight.grad.abs().sum() > 0
    model.net.zero_grad()


def test_missing_demand_is_flagged(data, fitted):
    w = build_windows(data, "2025-06-01", "2025-06-01", regions=["BC"])
    holed = w._series["BC"].load.copy()
    holed[w.rows["known_end"][0] - 5] = np.nan
    w._series["BC"] = replace(w._series["BC"], load=holed)
    tokens, _ = fitted["clock"]._inputs(w, np.array([7000.0]))
    assert tokens[0, 336 - 5, :2].tolist() == [0, 0] and tokens[0, 336 - 4, 1] == 1
    assert np.isfinite(fitted["clock"].predict(w)).all()
