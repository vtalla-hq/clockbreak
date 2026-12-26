import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("onnxruntime", reason="needs `uv sync --group export`")
pytest.importorskip("onnxscript", reason="needs `uv sync --group export`")

from clockbreak.export import ParityError, check_parity, run_onnx, to_onnx  # noqa: E402

F = 5


class Tiny(nn.Module):
    """Only here to exercise the export. Not one of the project's models."""

    def __init__(self):
        super().__init__()
        self.past, self.next, self.drop = nn.Linear(336, 24), nn.Linear(F, 1), nn.Dropout(0.5)

    def forward(self, history, future):
        return self.drop(torch.tanh(self.past(history[:, :, 0])) + self.next(future).squeeze(-1))


@pytest.fixture
def batch():
    torch.manual_seed(0)
    return torch.randn(4, 336, F + 1), torch.randn(4, 24, F)


def test_onnx_matches_pytorch_at_batch_sizes_not_used_for_export(batch, tmp_path):
    net, path = Tiny(), tmp_path / "tiny.onnx"
    assert to_onnx(net, *batch, path) < 1e-5
    history, future = torch.randn(7, 336, F + 1), torch.randn(7, 24, F)
    check_parity(net, path, history, future)
    got = run_onnx(path, history.numpy(), future.numpy())
    assert got.shape == (7, 24) and np.ptp(got) > 0


def test_parity_check_notices_a_small_weight_change(batch, tmp_path):
    net, path = Tiny(), tmp_path / "tiny.onnx"
    to_onnx(net, *batch, path)
    with torch.no_grad():
        net.next.bias += 0.001
    with pytest.raises(ParityError):
        check_parity(net, path, *batch)


def test_a_file_that_fails_the_check_is_not_left_behind(batch, tmp_path, monkeypatch):
    monkeypatch.setattr("clockbreak.export.run_onnx", lambda *_: np.zeros((4, 24), dtype="float32"))
    with pytest.raises(ParityError):
        to_onnx(Tiny(), *batch, tmp_path / "tiny.onnx")
    assert not (tmp_path / "tiny.onnx").exists()
