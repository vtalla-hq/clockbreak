"""Save a trained PyTorch network as ONNX, and refuse if ONNX Runtime doesn't give the same answers.

    to_onnx(net, history, future, "net.onnx")
    run_onnx("net.onnx", history, future)  # NumPy in and out, no PyTorch needed

`net` takes (batch, 336, F + 1) history and (batch, 24, F) future and returns (batch, 24), as in src/model/network.py.
Needs `uv sync --group export`.
"""

from pathlib import Path

import numpy as np

RTOL, ATOL = 1e-4, 1e-5  # float32 kernels differ slightly; the output is scaled demand, so 1e-5 is far below 1 MW


class ParityError(AssertionError):
    pass


def run_onnx(path: str | Path, history: np.ndarray, future: np.ndarray) -> np.ndarray:
    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {"history": history, "future": future})[0]


def check_parity(net, path: str | Path, history, future) -> float:
    """Largest absolute difference between PyTorch and ONNX Runtime. Raises ParityError above the tolerance."""
    import torch

    net.eval()
    with torch.no_grad():
        want = net(history, future).numpy()
    got = run_onnx(path, history.numpy(), future.numpy())
    if got.shape != want.shape or not np.allclose(got, want, rtol=RTOL, atol=ATOL):
        raise ParityError(f"{path}: ONNX output differs from PyTorch")
    return float(np.abs(got - want).max())


def to_onnx(net, history, future, path: str | Path) -> float:
    """Export, then compare on the given batch and on one row alone. Pass at least two real windows.

    Returns the largest difference seen. A file that fails the comparison is deleted.
    """
    import torch

    if len(history) < 2:
        raise ValueError("pass at least two windows, so a network frozen to one batch size is caught")
    path = Path(path)
    net = net.cpu().eval()  # dropout must be off
    batch = torch.export.Dim("batch")
    torch.onnx.export(
        net, (history, future), str(path), input_names=["history", "future"], output_names=["demand"],
        dynamic_shapes=({0: batch}, {0: batch}), dynamo=True, external_data=False, verbose=False,
    )  # fmt: skip
    try:
        return max(check_parity(net, path, history[:n], future[:n]) for n in (len(history), 1))
    except Exception:
        path.unlink(missing_ok=True)
        raise
