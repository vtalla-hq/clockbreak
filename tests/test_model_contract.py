"""What the owner's from-scratch model must do. Delete a skip mark when that part is ready."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from clockbreak.config import HISTORY_HOURS, HORIZON
from clockbreak.leakage import check_forecaster
from clockbreak.windows import build_windows

owner_builds = pytest.mark.skip(reason="OWNER BUILDS src/model: see docs/OWNER_TASK.md")


@pytest.fixture
def parts(data):
    from model.dataset import DemandDataset
    from model.network import DemandNet

    torch.manual_seed(0)
    windows = build_windows(data, "2025-05-01", "2025-05-12")
    scale = {r: (float(np.nanmean(s[:"2025-04"])), float(np.nanstd(s[:"2025-04"]))) for r, s in data.load.items()}
    dataset = DemandDataset(windows, scale)
    return dataset, lambda: DemandNet(len(windows.feature_names), hidden=32), len(windows.feature_names)


@owner_builds
def test_shapes(parts):
    dataset, make_net, f = parts
    batch = next(iter(DataLoader(dataset, batch_size=4)))
    assert batch["history"].shape == (4, HISTORY_HOURS, f + 1)
    assert batch["future"].shape == (4, HORIZON, f)
    assert batch["target"].shape == (4, HORIZON)
    assert all(torch.isfinite(v).all() and v.dtype == torch.float32 for v in batch.values())
    assert batch["target"].abs().max() < 10  # scaled, not raw MW
    assert make_net()(batch["history"], batch["future"]).shape == (4, HORIZON)


@owner_builds
def test_can_overfit_one_batch(parts):
    """A network that cannot memorise eight days has a bug, whatever its real score."""
    from model.train import train

    dataset, make_net, _ = parts
    one_batch = DataLoader(torch.utils.data.Subset(dataset, range(8)), batch_size=8)
    losses = train(make_net(), one_batch, epochs=400, lr=5e-3)
    assert len(losses) == 400
    assert losses[-1] < 0.05 * losses[0]


@owner_builds
def test_resume_equals_never_stopping(parts, tmp_path):
    from model.train import train

    dataset, make_net, _ = parts

    def loader():
        return DataLoader(dataset, batch_size=8, shuffle=True)

    torch.manual_seed(1)
    start = make_net().state_dict()

    def fresh():
        net = make_net()
        net.load_state_dict(start)
        return net

    straight = fresh()
    all_losses = train(straight, loader(), epochs=4, checkpoint=tmp_path / "straight.pt")
    train(fresh(), loader(), epochs=2, checkpoint=tmp_path / "stopped.pt")
    torch.manual_seed(999)  # a new process would not share the old random state
    resumed = fresh()
    resumed_losses = train(resumed, loader(), epochs=4, checkpoint=tmp_path / "stopped.pt")
    np.testing.assert_allclose(resumed_losses, all_losses, rtol=1e-5)
    for a, b in zip(straight.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(a, b)


@owner_builds
def test_no_leakage_and_saved_model_matches(data, tmp_path):
    from model.forecaster import ScratchForecaster

    model = ScratchForecaster(epochs=1)
    model.fit(build_windows(data, "2025-04-01", "2025-05-31"), None)
    windows = build_windows(data, "2025-06-10", "2025-06-20")
    assert check_forecaster(model, data, windows) == 9
    before = model.predict(windows.without_targets())
    assert before.shape == (len(windows), HORIZON) and before.mean() > 1000  # back in MW
    model.save(tmp_path)
    np.testing.assert_allclose(ScratchForecaster.load(tmp_path).predict(windows.without_targets()), before, rtol=1e-5)
