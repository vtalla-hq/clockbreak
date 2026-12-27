"""A small Transformer encoder, with everything it needs in this one file.

The training code here is private to this model on purpose. The owner's network in src/model must have its own
dataset class and training loop, written by the owner: don't import from this file or copy it there.
"""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for repeatable CUDA results; set before torch
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

from baselines.common import early_stopping_split, levels, log_fit  # noqa: E402
from clockbreak.config import HISTORY_HOURS, ISSUE_LEAD_HOURS, REGIONS  # noqa: E402
from clockbreak.features import feature_names  # noqa: E402
from clockbreak.forecaster import Forecaster  # noqa: E402
from clockbreak.windows import HORIZON  # noqa: E402

# Chosen on January to October 2026 by baselines.run_models; one choice for both feature sets.
DEFAULTS = {"width": 96, "layers": 3, "dropout": 0.1, "lr": 1e-3, "epochs": 24, "batch": 128}
ATTENTION = [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]  # flash was 3 times faster on an RTX 3060, and repeatable
SPREAD = 0.15  # demand / level - 1 is roughly this big, so divide by it
MAX_GAP = ISSUE_LEAD_HOURS + max(r.lag_hours for r in REGIONS.values())


class _Net(nn.Module):
    """One token per hour: 336 past hours, then the 24 to forecast."""

    def __init__(self, n_features, width, layers, dropout):
        super().__init__()
        self.embed = nn.Linear(n_features + 3, width)  # + demand, demand-is-known, is-target
        self.place = nn.Embedding(MAX_GAP + HISTORY_HOURS + HORIZON, width)  # hours before or after local midnight
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout, "gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, nn.LayerNorm(width), enable_nested_tensor=False)
        self.out = nn.Linear(width, 1)

    def forward(self, tokens, place):
        return self.out(self.encoder(self.embed(tokens) + self.place(place))[:, -HORIZON:]).squeeze(-1)


class TransformerForecaster(Forecaster):
    name = "transformer"

    def __init__(self, feature_set="clock", weather="none", seed=0, checkpoint_dir=None, device=None, **settings):
        super().__init__(feature_set, weather, seed)
        if unknown := settings.keys() - DEFAULTS.keys():
            raise TypeError(f"unknown settings {sorted(unknown)}")
        self.settings = DEFAULTS | settings
        self.checkpoint_dir = checkpoint_dir and Path(checkpoint_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(4)

    def _new_net(self):
        s = self.settings
        n = len(feature_names(self.feature_set, self.weather))
        return _Net(n, s["width"], s["layers"], s["dropout"]).to(self.device)

    def _inputs(self, windows, level):
        """Missing demand becomes 0 (the window's own average) with a flag saying it's missing."""
        n, f = len(windows), len(windows.feature_names)
        tokens = np.zeros((n, HISTORY_HOURS + HORIZON, f + 3), dtype="float32")
        for i in range(n):
            mw, x = windows.history(i)
            tokens[i, :HISTORY_HOURS, 0] = np.nan_to_num((mw / level[i] - 1) / SPREAD)
            tokens[i, :HISTORY_HOURS, 1] = ~np.isnan(mw)
            tokens[i, HISTORY_HOURS:, 2] = 1
            tokens[i, :HISTORY_HOURS, 3:], tokens[i, HISTORY_HOURS:, 3:] = x, windows.future_x(i)
        gap = (windows.rows["start"] - windows.rows["known_end"]).to_numpy()
        past = np.arange(HISTORY_HOURS) - HISTORY_HOURS - gap[:, None]
        place = np.concatenate([past, np.tile(np.arange(HORIZON), (n, 1))], axis=1) + MAX_GAP + HISTORY_HOURS
        # Only observed weather can be missing; the clock and the sun never are.
        return torch.from_numpy(np.nan_to_num(tokens)).to(self.device), torch.from_numpy(place).to(self.device)

    def _tensors(self, windows):
        level, parts = levels(windows), []
        for k in range(0, len(windows), 1024):  # in pieces: all of it at once is a lot of main memory
            keep = np.arange(len(windows)) // 1024 == k // 1024
            parts.append(self._inputs(windows.subset(keep), level[keep]))
        y = torch.from_numpy(((windows.targets() / level[:, None] - 1) / SPREAD).astype("float32"))
        return *(torch.cat(p) for p in zip(*parts, strict=True)), y.to(self.device)

    def fit(self, train, tune):
        train, valid = early_stopping_split(train, tune)
        data, held_out, s = self._tensors(train), self._tensors(valid), self.settings
        torch.manual_seed(self.seed)
        net = self._new_net()
        opt = torch.optim.AdamW(net.parameters(), weight_decay=0.01)
        steps = math.ceil(len(train) / s["batch"])
        state = {"epoch": 0, "curve": [], "best": None}
        path = self.checkpoint_dir and self.checkpoint_dir / f"{self._fingerprint(data, held_out)}.pt"
        if path and path.exists():
            state = torch.load(path, map_location=self.device, weights_only=True)
            net.load_state_dict(state["net"])
            opt.load_state_dict(state["opt"])

        was_deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            for epoch in range(state["epoch"], s["epochs"]):
                # Order and dropout depend on the seed and epoch alone, so a restart can't change them.
                torch.manual_seed(1000 * (self.seed + 1) + epoch)
                order = torch.randperm(len(train))
                net.train()
                for step, rows in enumerate(order.split(s["batch"])):
                    done = (epoch * steps + step + 1) / (s["epochs"] * steps)
                    opt.param_groups[0]["lr"] = s["lr"] * min(done / 0.05, (1 + math.cos(math.pi * done)) / 2)
                    tokens, place, y = (t[rows.to(self.device)] for t in data)
                    with sdpa_kernel(ATTENTION), torch.autocast(self.device, torch.bfloat16):
                        guess = net(tokens, place)
                    opt.zero_grad()
                    (guess.float() - y).abs().mean().backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                error = float((self._run(net, *held_out[:2]) - held_out[2]).abs().mean()) * SPREAD
                if not state["curve"] or error < min(state["curve"]):
                    state["best"] = {k: v.clone() for k, v in net.state_dict().items()}
                state["curve"].append(error)
                if path:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    everything = state | {"epoch": epoch + 1, "net": net.state_dict(), "opt": opt.state_dict()}
                    torch.save(everything, path.with_suffix(".tmp"))
                    path.with_suffix(".tmp").replace(path)  # never leaves a half-written checkpoint
        finally:
            torch.use_deterministic_algorithms(was_deterministic)
        self.curve = state["curve"]
        net.load_state_dict(state["best"])
        self.net = net
        log_fit(s, self.curve)

    def _fingerprint(self, *groups) -> str:
        """A checkpoint is only picked up by a run with the same data, settings and seed."""
        h = hashlib.sha256(json.dumps([self.settings, self.seed, self.feature_set, self.weather]).encode())
        for tokens, _, y in groups:
            h.update(y.cpu().numpy().tobytes())
            h.update(tokens.double().sum(dim=1).cpu().numpy().tobytes())
        return f"transformer-{h.hexdigest()[:16]}"

    @torch.no_grad()
    def _run(self, net, tokens, place):
        net.eval()
        with sdpa_kernel(ATTENTION):
            return torch.cat([net(t, p) for t, p in zip(tokens.split(256), place.split(256), strict=True)])

    def predict(self, windows):
        level = levels(windows)
        parts = []
        for k in range(0, len(windows), 1024):
            keep = np.arange(len(windows)) // 1024 == k // 1024
            parts.append(self._run(self.net, *self._inputs(windows.subset(keep), level[keep])).double().cpu().numpy())
        return (np.concatenate(parts) * SPREAD + 1) * level[:, None]

    def last_layer(self) -> nn.Module:
        """For adapt.repair, which tunes only this layer on a few new days."""
        return self.net.out

    def loss(self, windows) -> torch.Tensor:
        """The training loss on `windows`, with gradients."""
        tokens, place, y = self._tensors(windows)
        return (self.net(tokens, place) - y).abs().mean()

    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        about = {"feature_set": self.feature_set, "weather": self.weather, "seed": self.seed, **self.settings}
        torch.save({"about": about, "net": self.net.state_dict()}, Path(folder) / "model.pt")

    @classmethod
    def load(cls, folder, device=None):
        saved = torch.load(Path(folder) / "model.pt", map_location="cpu", weights_only=True)
        model = cls(device=device, **saved["about"])
        model.net = model._new_net()
        model.net.load_state_dict(saved["net"])
        return model
