import shutil
import sys
from pathlib import Path

import mlflow
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # `api` is run from the repo, not installed

from api import daily, record  # noqa: E402
from api.demo import at  # noqa: E402
from clockbreak.data import load_demand  # noqa: E402

EVENING = pd.Timestamp("2026-12-10 01:17", tz="UTC")  # the evening of 9 December in Canada


@pytest.fixture(autouse=True, scope="session")
def private_store(tmp_path_factory):
    """One throwaway MLflow store for these tests (making one takes seconds) and a fixed committer."""
    folder = tmp_path_factory.mktemp("mlflow")
    with pytest.MonkeyPatch.context() as m:
        m.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(folder / 'm.db').as_posix()}")
        for who in ("AUTHOR", "COMMITTER"):
            m.setenv(f"GIT_{who}_NAME", "test")
            m.setenv(f"GIT_{who}_EMAIL", "test@example.invalid")
        mlflow.create_experiment("clockbreak", (folder / "artifacts").as_uri())
        yield


@pytest.fixture(scope="session")
def open_data(staged):
    """SYNTHETIC demand with the seal off, as the owner would run it."""
    return load_demand(staged, unseal=True)


@pytest.fixture
def rec_dir(tmp_path):
    return record.open_record(tmp_path / "record")


@pytest.fixture(scope="session")
def _first_forecast(tmp_path_factory, open_data, private_store):
    folder = record.open_record(tmp_path_factory.mktemp("live") / "record")
    with at(EVENING):
        daily.forecast(folder, open_data)
    return folder


@pytest.fixture
def one_forecast(_first_forecast, tmp_path):
    return Path(shutil.copytree(_first_forecast, tmp_path / "copy"))
