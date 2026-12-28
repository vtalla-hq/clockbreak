"""The training loop, with a checkpoint after every epoch."""

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def loss_fn(forecast, target):
    """Absolute error, like the scores, but squared below a quarter of a standard deviation. Plain absolute error has
    the same slope however small the miss, so training kept jumping around the answer."""
    return nn.functional.smooth_l1_loss(forecast, target, beta=0.25)


def batch_loss(net: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    device = next(net.parameters()).device
    history, future, target = (batch[k].to(device) for k in ("history", "future", "target"))
    return loss_fn(net(history, future), target)


def mean_loss(net: nn.Module, loader: DataLoader, optimiser: torch.optim.Optimizer | None = None) -> float:
    """Mean loss per window over one pass; trains when given an optimiser."""
    net.train(optimiser is not None)
    total = torch.zeros((), device=next(net.parameters()).device)
    count = 0
    with torch.set_grad_enabled(optimiser is not None):
        for batch in loader:
            loss = batch_loss(net, batch)
            if optimiser:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            size = len(batch["target"])
            total += loss.detach() * size  # stays on the device, so the GPU isn't made to wait every step
            count += size
    return total.item() / count


def train(
    net: nn.Module,
    loader: DataLoader,
    epochs: int,
    lr: float = 1e-3,
    checkpoint: Path | None = None,
    *,
    seed: int = 0,
    decay: float = 1.0,
    valid: DataLoader | None = None,
    curve: list | None = None,
) -> list:
    """Train `net` in place and return the mean loss of every epoch from epoch 0.

    With `checkpoint`, everything needed to continue is saved after each epoch. If the file already exists, it is
    loaded and training carries on until `epochs` in total, to the same weights as if it had never stopped: batch
    order and dropout are drawn from (seed, epoch) alone, and epoch k's learning rate is lr * decay**k.

    With `valid`, `net` ends with the weights of the epoch that had the lowest loss on it, and `curve` (a list) is
    filled with those losses.
    """
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    losses, scores, best = [], [], None
    if checkpoint and Path(checkpoint).exists():
        try:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except Exception as e:
            raise RuntimeError(f"{checkpoint} is damaged; delete it to train again from the start") from e
        if saved["epoch"] > epochs:
            raise ValueError(f"{checkpoint} already holds {saved['epoch']} epochs, more than {epochs}")
        net.load_state_dict(saved["net"])
        optimiser.load_state_dict(saved["optimiser"])
        losses, scores, best = saved["losses"], saved["scores"], saved["best"]

    # Seeding every epoch must not change the caller's random numbers, and cuDNN repeats itself only when told to.
    with torch.random.fork_rng(), torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
        for epoch in range(len(losses), epochs):
            torch.manual_seed(1_000_000 * seed + epoch)
            if loader.generator is not None:
                loader.generator.manual_seed(1_000_000 * seed + epoch)
            for group in optimiser.param_groups:
                group["lr"] = lr * decay**epoch
            losses.append(mean_loss(net, loader, optimiser))
            if valid:
                scores.append(mean_loss(net, valid))
                if np.nanargmin(scores) == epoch:
                    best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if checkpoint:
                state = {
                    "epoch": epoch + 1, "net": net.state_dict(), "optimiser": optimiser.state_dict(),
                    "losses": losses, "scores": scores, "best": best,
                }  # fmt: skip
                partial = Path(f"{checkpoint}.partial")
                torch.save(state, partial)
                os.replace(partial, checkpoint)  # a stop while writing leaves the previous epoch's file whole
    if best:
        net.load_state_dict(best)
    if curve is not None:
        curve[:] = scores
    return losses
