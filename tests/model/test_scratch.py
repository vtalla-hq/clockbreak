from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from adapt.repair import LastLayerTunable, fine_tune_last_layer
from baselines.common import early_stopping_split
from clockbreak.config import HISTORY_HOURS, HORIZON
from clockbreak.leakage import LeakError, check_forecaster
from clockbreak.windows import build_windows
from model import dataset as dataset_module
from model import forecaster as forecaster_module
from model.dataset import DemandDataset, fill_gaps
from model.forecaster import ScratchForecaster, work_out_scale
from model.network import RECEPTIVE_FIELD, WEEK, DemandNet
from model.train import mean_loss, train

SMALL = {"hidden": 16, "epochs": 3, "batch": 32, "lr": 3e-3}


def build(data, first, last, feature_set="clock"):
    return build_windows(data, first, last, feature_set=feature_set).complete()


def fit(data, seed=0, tune=("2025-07-01", "2025-07-07"), **kwargs):
    model = ScratchForecaster(seed=seed, **{"device": "cpu"} | SMALL | kwargs)
    model.fit(build(data, "2025-05-01", "2025-06-10"), build(data, *tune))
    return model


@pytest.fixture(scope="module")
def fitted(data):
    return fit(data)


@pytest.fixture(scope="module")
def ahead(data):
    return build_windows(data, "2025-10-30", "2025-11-05")  # spans a clock change


def with_gaps(windows, region, positions):
    """The same windows with demand missing at these places on the region's hourly grid."""
    load = windows._series[region].load.copy()
    load[positions] = np.nan
    return replace(windows, _series=windows._series | {region: replace(windows._series[region], load=load)})


def test_the_last_hour_sees_at_least_a_week():
    torch.manual_seed(0)
    net = DemandNet(3, hidden=8)
    seen = []
    # Hook the layer that enters the convolutions, so the weekly mean taken off demand doesn't count as sight.
    net.enter.register_forward_hook(lambda _m, _i, out: (out.retain_grad(), seen.append(out))[0])
    net(torch.randn(1, HISTORY_HOURS, 4), torch.randn(1, HORIZON, 3)).sum().backward()
    reached = seen[0].grad[0].abs().sum(1).nonzero()
    assert HISTORY_HOURS - reached.min() == min(RECEPTIVE_FIELD, HISTORY_HOURS) >= WEEK


def test_gaps_are_filled_from_the_same_window_only(data):
    clean = build_windows(data, "2025-06-01", "2025-06-02", regions=["BC"])
    end = clean.rows["known_end"][0]
    w = with_gaps(clean, "BC", [end - 5, end - 5 - 48])
    want = np.delete(clean.history(0)[0].reshape(14, 24)[:, 19], [11, 13]).mean()
    scale = {"BC": (7000.0, 1000.0)}
    item = DemandDataset(w, scale)[0]
    assert item["history"][-5, 0].item() == pytest.approx((want - 7000) / 1000, abs=1e-5)
    assert all(torch.isfinite(v).all() for v in item.values())
    whole = np.arange(2 * 336, dtype=float).reshape(2, 336)
    whole[1, 3::24] = np.nan  # an hour missing on all 14 days: only the window's mean is left
    assert fill_gaps(whole)[1, 3] == pytest.approx(np.nanmean(whole[1]))
    with pytest.raises(ValueError, match="no published demand"):
        fill_gaps(np.full((1, 336), np.nan))


def test_a_gap_reaches_neither_the_weights_nor_the_forecast(data):
    windows = build(data, "2025-05-01", "2025-06-10")
    holed = with_gaps(windows, "BC", [windows.rows["known_end"][20] - 30]).complete()
    assert any(np.isnan(holed.history(i)[0]).any() for i in range(len(holed)))
    model = ScratchForecaster(device="cpu", **SMALL)
    model.fit(holed, build(data, "2025-07-01", "2025-07-07"))
    assert np.isfinite(model.losses).all() and np.isfinite(model.predict(holed)).all()


def test_missing_targets_are_refused(data):
    w = build_windows(data, "2025-06-01", "2025-06-02", regions=["BC"])
    with pytest.raises(ValueError, match="target"):
        DemandDataset(with_gaps(w, "BC", [w.rows["start"][1]]), {"BC": (7000.0, 1000.0)})


def test_scale_ignores_held_out_days(data, fitted):
    train_windows = build(data, "2025-05-01", "2025-06-10")
    want = work_out_scale(train_windows)
    bc = train_windows.targets()[train_windows.rows["region"] == "BC"]
    assert want["BC"] == (pytest.approx(bc.mean()), pytest.approx(bc.std()))
    assert fitted.scale == want
    # January is far colder than May, so a scale that included it would move.
    assert fit(data, tune=("2025-01-20", "2025-01-26"), epochs=1).scale == want
    alone = ScratchForecaster(device="cpu", **SMALL | {"epochs": 1})
    alone.fit(train_windows, None)
    assert alone.scale == work_out_scale(early_stopping_split(train_windows, None)[0]) != want


def test_seeds_repeat_and_differ(data, fitted, ahead):
    torch.manual_seed(999)
    np.testing.assert_array_equal(fit(data).predict(ahead), fitted.predict(ahead))
    assert not np.allclose(fit(data, seed=1).predict(ahead), fitted.predict(ahead), rtol=1e-4)


def test_the_seed_sets_the_starting_weights():
    a, b, again = (ScratchForecaster(seed=seed, device="cpu", **SMALL)._new_net().enter.weight for seed in (0, 1, 0))
    assert torch.equal(a, again) and not torch.equal(a, b)


def test_the_learning_rate_falls_and_dropout_is_off_when_validating(data):
    windows = build(data, "2025-06-01", "2025-06-08")
    batches = DataLoader(DemandDataset(windows, work_out_scale(windows)), 8)
    net, rates, dropping = DemandNet(len(windows.feature_names), hidden=8, dropout=0.5), [], []
    net.register_forward_hook(lambda m, _i, _o: dropping.append((m.training, torch.is_grad_enabled())))
    step = torch.optim.Adam.step
    with pytest.MonkeyPatch.context() as m:
        m.setattr(torch.optim.Adam, "step", lambda o, *a: (rates.append(o.param_groups[0]["lr"]), step(o, *a))[1])
        train(net, batches, epochs=3, lr=1e-2, decay=0.5, valid=batches)
    assert sorted(set(rates), reverse=True) == pytest.approx([1e-2, 5e-3, 2.5e-3])
    n = len(batches)
    assert dropping == ([(True, True)] * n + [(False, False)] * n) * 3


def test_predicting_leaves_the_global_random_state_alone(fitted, ahead):
    before = torch.random.get_rng_state()
    fitted.predict(ahead)
    assert torch.equal(before, torch.random.get_rng_state())


def test_the_seed_sets_the_batch_order_even_from_the_same_weights(data):
    windows = build(data, "2025-06-01", "2025-06-08")
    batches = DataLoader(DemandDataset(windows, work_out_scale(windows)), 8, shuffle=True)
    torch.manual_seed(0)
    net = DemandNet(len(windows.feature_names), hidden=8)
    start = {k: v.clone() for k, v in net.state_dict().items()}

    def losses(seed):
        net.load_state_dict(start)
        return train(net, batches, epochs=2, seed=seed)

    assert losses(0) == losses(0) != losses(1)


def test_a_stopped_fit_resumes_to_the_same_model(data, fitted, ahead, tmp_path, monkeypatch):
    """Dropout, the falling learning rate and the best epoch have to survive a stop as well."""
    real, epochs = torch.save, []

    def dies_after_the_second_epoch(*a, **k):
        if len(epochs) == 2:
            open(a[1], "wb").close()  # stopped while writing the third
            raise KeyboardInterrupt
        epochs.append(1)
        real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(torch, "save", dies_after_the_second_epoch)
        with pytest.raises(KeyboardInterrupt):
            fit(data, checkpoint_dir=tmp_path)
    (path,) = tmp_path.glob("*.pt")
    assert torch.load(path, map_location="cpu", weights_only=True)["epoch"] == 2
    torch.manual_seed(999)
    resumed = fit(data, checkpoint_dir=tmp_path)
    assert resumed.losses == fitted.losses and resumed.curve == fitted.curve
    np.testing.assert_array_equal(resumed.predict(ahead), fitted.predict(ahead))
    assert list(tmp_path.glob("*.pt")) == [path]


def test_other_runs_do_not_pick_up_the_checkpoint(data, tmp_path):
    runs = [{}, {"seed": 1}, {"lr": 1e-3}, {"tune": ("2025-07-02", "2025-07-08")}]
    for n, change in enumerate(runs, 1):
        fit(data, checkpoint_dir=tmp_path, **{"epochs": 1} | change)
        assert len(list(tmp_path.glob("*.pt"))) == n


def test_a_checkpoint_from_other_code_or_a_damaged_one_is_not_used(data, tmp_path, monkeypatch):
    fit(data, checkpoint_dir=tmp_path, epochs=1)
    (path,) = tmp_path.glob("*.pt")
    path.write_bytes(path.read_bytes()[:500])
    with pytest.raises(RuntimeError, match="delete it"):
        fit(data, checkpoint_dir=tmp_path, epochs=1)
    monkeypatch.setattr(forecaster_module, "CODE", [b"changed"])
    fit(data, checkpoint_dir=tmp_path, epochs=1)
    assert len(list(tmp_path.glob("*.pt"))) == 2


def test_the_best_epoch_is_kept(data):
    """The held-out targets are mirrored about the starting forecast, so the more it learns the worse they fit."""
    windows = build(data, "2025-05-01", "2025-06-10")
    part = DemandDataset(windows, work_out_scale(windows))
    held_out = DemandDataset(windows, work_out_scale(windows))
    level = held_out.tensors["history"][:, -WEEK:, 0].mean(1, keepdim=True)
    held_out.tensors["target"] = 2 * level - held_out.tensors["target"]
    torch.manual_seed(0)
    net, curve = DemandNet(len(windows.feature_names), hidden=16), []
    train(net, DataLoader(part, 32, shuffle=True), 4, 3e-3, valid=DataLoader(held_out, 512), curve=curve)
    assert np.argmin(curve) == 0 and curve[-1] > 1.2 * curve[0]
    assert mean_loss(net, DataLoader(held_out, 512)) == pytest.approx(curve[0], rel=1e-5)


def test_leak_check_catches_a_history_that_runs_past_the_cutoff(data, fitted, ahead, monkeypatch):
    assert check_forecaster(fitted, data, ahead, per_region=7) == 21
    honest = dataset_module.WindowSet.history

    def late(self, i):
        row = self.rows.iloc[i]
        s, stop = self._series[row["region"]], row["known_end"] + 3
        return s.load[stop - HISTORY_HOURS : stop].astype("float32"), honest(self, i)[1]

    monkeypatch.setattr(dataset_module.WindowSet, "history", late)
    with pytest.raises(LeakError):
        check_forecaster(fitted, data, ahead)


def test_last_layer_repair(data, fitted):
    new = build(data, "2025-11-03", "2025-11-09")
    assert isinstance(fitted, LastLayerTunable)
    before = {k: v.clone() for k, v in fitted.net.state_dict().items()}
    tuned = fine_tune_last_layer(fitted, new)
    fitted.net.eval()
    assert tuned.loss(new).item() < fitted.loss(new).item()
    for name, weights in tuned.net.state_dict().items():
        assert torch.equal(weights, before[name]) == (not name.startswith("out."))
        assert torch.equal(fitted.net.state_dict()[name], before[name])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU; the CPU versions always run")
def test_gpu_fit_repeats_resumes_and_loads_on_the_cpu(data, ahead, tmp_path):
    whole = fit(data, device="cuda", checkpoint_dir=tmp_path / "a")
    again = fit(data, device="cuda")
    np.testing.assert_array_equal(whole.predict(ahead), again.predict(ahead))
    whole.save(tmp_path)
    on_cpu = ScratchForecaster.load(tmp_path, device="cpu")
    np.testing.assert_allclose(on_cpu.predict(ahead), whole.predict(ahead), rtol=1e-4)
