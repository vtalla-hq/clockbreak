"""Connects DemandDataset, DemandNet and train() to the scoring harness."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines.common import early_stopping_split, log_fit
from clockbreak.features import feature_names
from clockbreak.forecaster import Forecaster
from clockbreak.windows import WindowSet

from .dataset import DemandDataset
from .network import DemandNet
from .train import batch_loss
from .train import train as run_training

CODE = [Path(__file__).with_name(f"{name}.py").read_bytes() for name in ("dataset", "network", "train")]

# Chosen on January to October 2026 by baselines.run_models; one choice for both feature sets.
DEFAULTS = {"hidden": 64, "dropout": 0.1, "lr": 1e-3, "epochs": 20, "batch": 128}
LAST_LR = 0.05  # the learning rate falls by the same factor every epoch, towards this share of where it began


def work_out_scale(windows: WindowSet) -> dict[str, tuple[float, float]]:
    """Region -> (mean, std) of the demand in these windows. Pass training windows only."""
    mw, region = windows.targets(), windows.rows["region"].to_numpy()
    return {str(r): (float(mw[region == r].mean()), float(mw[region == r].std())) for r in np.unique(region)}


class ScratchForecaster(Forecaster):
    name = "scratch-net"

    def __init__(
        self, feature_set="clock", weather="none", seed=0, checkpoint_dir: Path | None = None, device=None, **settings
    ):
        super().__init__(feature_set, weather, seed)
        if weather != "none":
            raise ValueError("scratch-net has no way to scale temperatures or fill gaps in them; use weather='none'")
        if unknown := settings.keys() - DEFAULTS.keys():
            raise TypeError(f"unknown settings {sorted(unknown)}")
        self.settings = DEFAULTS | settings
        self.checkpoint_dir = checkpoint_dir and Path(checkpoint_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _new_net(self) -> DemandNet:
        n = len(feature_names(self.feature_set, self.weather))
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)
            return DemandNet(n, self.settings["hidden"], self.settings["dropout"]).to(self.device)

    def fit(self, train, tune):
        """`tune`, or the last training year when it is None, only picks the epoch whose weights are kept."""
        part, held_out = early_stopping_split(train, tune)
        self.scale = work_out_scale(part)
        data, valid = DemandDataset(part, self.scale), DemandDataset(held_out, self.scale)
        checkpoint = None
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = self.checkpoint_dir / f"{self._fingerprint(data, valid)}.pt"
        s, self.net, self.curve = self.settings, self._new_net(), []
        self.losses = run_training(
            self.net, DataLoader(data, s["batch"], shuffle=True), s["epochs"], s["lr"], checkpoint,
            seed=self.seed, decay=LAST_LR ** (1 / s["epochs"]), valid=DataLoader(valid, 512), curve=self.curve,
        )  # fmt: skip
        log_fit(s, self.curve)

    def _fingerprint(self, *datasets) -> str:
        """A checkpoint is only picked up by a run with the same data, settings, seed, feature set and code."""
        h = hashlib.sha256(json.dumps([self.settings, LAST_LR, self.seed, self.feature_set, self.scale]).encode())
        for source in CODE:
            h.update(source)
        for d in datasets:
            for name, values in d.tensors.items():
                h.update(f"{name}{tuple(values.shape)}".encode())
                h.update(values.numpy())
        return f"scratch-net-{h.hexdigest()[:16]}"

    def predict(self, windows):
        data = DemandDataset(windows.without_targets(), self.scale)
        device = next(self.net.parameters()).device
        self.net.eval()
        batches = DataLoader(data, 512, generator=torch.Generator())  # its own, or it would move the global one
        with torch.no_grad():
            out = [self.net(b["history"].to(device), b["future"].to(device)).cpu() for b in batches]
        mean, std = np.array([self.scale[r] for r in windows.rows["region"]]).T[:, :, None]
        return torch.cat(out).double().numpy() * std + mean

    def last_layer(self):
        return self.net.out

    def loss(self, windows):
        """The training loss on all of `windows`, with gradients, in scaled units (adapt.repair uses it)."""
        return batch_loss(self.net, DemandDataset(windows, self.scale).tensors)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        about = {"feature_set": self.feature_set, "weather": self.weather, "seed": self.seed, **self.settings}
        net = {k: v.cpu() for k, v in self.net.state_dict().items()}
        torch.save({"about": about, "scale": self.scale, "net": net}, folder / "model.pt")

    @classmethod
    def load(cls, folder, device=None):
        saved = torch.load(Path(folder) / "model.pt", map_location="cpu", weights_only=True)
        model = cls(device=device, **saved["about"])
        model.scale, model.net = saved["scale"], model._new_net()
        model.net.load_state_dict(saved["net"])
        return model
