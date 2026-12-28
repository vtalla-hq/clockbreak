"""Export the trained seed-0 networks to ONNX and compare them with PyTorch on every January to October 2026 window.

    python -m model.export_check

Needs CLOCKBREAK_STAGED_DIR. Training is picked up from data/checkpoints when it is there. Stays sealed.
"""

import numpy as np
import torch

from clockbreak import config
from clockbreak.data import load_demand
from clockbreak.evaluate import ROOT
from clockbreak.export import check_parity, run_onnx, to_onnx
from clockbreak.windows import build_windows

from .dataset import DemandDataset
from .forecaster import ScratchForecaster


def main():
    data = load_demand()
    for inputs in ("clock", "clock_sun"):
        ahead = build_windows(data, config.TUNE_START, config.TUNE_END, feature_set=inputs)
        known = ahead.rows["issue_utc"].min()
        past = build_windows(data, config.TRAIN_START, config.TRAIN_END, published_by=known, feature_set=inputs)
        model = ScratchForecaster(inputs, checkpoint_dir=ROOT / "data" / "checkpoints")
        model.fit(past.complete(), None)
        x = DemandDataset(ahead.without_targets(), model.scale).tensors
        path = ROOT / "data" / f"scratch-net-{inputs}.onnx"
        to_onnx(model.net, x["history"][:8], x["future"][:8], path)
        gap = check_parity(model.net, path, x["history"], x["future"])
        mean, std = np.array([model.scale[r] for r in ahead.rows["region"]]).T[:, :, None]
        mw = run_onnx(path, x["history"].numpy(), x["future"].numpy()) * std + mean
        mw_gap = np.abs(mw - model.predict(ahead)).max()
        print(f"{inputs}: {len(ahead)} windows, largest difference {gap:.1e} scaled, {mw_gap:.4f} MW ({path.name})")


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
