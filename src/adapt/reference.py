"""A deliberately tiny network. It exercises the last-layer repair until a real neural model exists.

It is a stand-in, not one of the project's compared models: it sees the tabular inputs, not the hourly history.
"""

import numpy as np
import torch
from torch import nn

from clockbreak.config import HORIZON
from clockbreak.forecaster import Forecaster


class TinyNet(Forecaster):
    name = "tiny-net-stand-in"
    epochs, batch, lr = 4, 4096, 3e-3

    def _table(self, windows):
        """Scaled inputs, and the recent mean load that turns outputs into MW."""
        t = windows.tabular()
        mean = t.pop("load_mean_last_24h").to_numpy()
        lags = t[["load_latest_same_hour", "load_7d", "load_14d"]].to_numpy()
        with np.errstate(invalid="ignore"):
            fallback = np.where(np.isnan(lags), 0, lags).sum(1) / np.maximum((~np.isnan(lags)).sum(1), 1)
        mean = np.where(np.isnan(mean), fallback, mean)
        mean = np.where(mean > 0, mean, self.typical if hasattr(self, "typical") else np.nanmean(mean))
        for c in ("load_latest_same_hour", "load_7d", "load_14d"):
            t[c] = np.log(t[c] / mean).fillna(0)
        hour = np.eye(24)[t.pop("local_hour").to_numpy(dtype=int)]
        day = np.eye(7)[t.pop("day_of_week").to_numpy(dtype=int)]
        x = np.column_stack([t.fillna(0).to_numpy(), hour, day])
        return x.astype("float32"), mean

    def _tensors(self, windows):
        x, mean = self._table(windows)
        y = np.log(windows.targets().ravel() / mean) / self.y_scale
        return torch.from_numpy((x - self.mu) / self.sd), torch.from_numpy(y.astype("float32"))

    def fit(self, train, tune):
        torch.manual_seed(self.seed)
        x, mean = self._table(train)
        self.typical = float(mean.mean())
        self.mu, self.sd = x.mean(0), np.maximum(x.std(0), 1e-3)
        y = np.log(train.targets().ravel() / mean)
        self.y_scale = float(y.std())
        x = torch.from_numpy((x - self.mu) / self.sd)
        y = torch.from_numpy((y / self.y_scale).astype("float32"))
        self.net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 1))
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        for _ in range(self.epochs):
            for i in torch.randperm(len(x)).split(self.batch):
                optimiser.zero_grad()
                nn.functional.mse_loss(self.net(x[i])[:, 0], y[i]).backward()
                optimiser.step()

    def last_layer(self):
        return self.net[-1]

    def loss(self, windows):
        x, y = self._tensors(windows)
        return nn.functional.mse_loss(self.net(x)[:, 0], y)

    def predict(self, windows):
        x, mean = self._table(windows)
        with torch.no_grad():
            out = self.net(torch.from_numpy((x - self.mu) / self.sd))[:, 0].double().numpy()
        return (np.exp(out * self.y_scale) * mean).reshape(-1, HORIZON)
