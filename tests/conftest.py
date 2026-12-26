import pytest

from clockbreak.data import load_demand
from clockbreak.synthetic import write_synthetic


@pytest.fixture(scope="session")
def staged(tmp_path_factory):
    """SYNTHETIC files in Project A's format, 2024 to mid December 2026."""
    return write_synthetic(tmp_path_factory.mktemp("staged"))


@pytest.fixture(scope="session")
def data(staged):
    return load_demand(staged)


@pytest.fixture
def private_mlflow(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    monkeypatch.chdir(tmp_path)  # artifacts land beside the store
    return tmp_path
