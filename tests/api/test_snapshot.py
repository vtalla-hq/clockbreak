import json

import pytest

pytest.importorskip("fastapi", reason="needs `uv sync --group api`")

from api import snapshot  # noqa: E402


class FakeAnswer:
    def __init__(self, body):
        self.body, self.text = body, json.dumps(body)

    def json(self):
        return self.body

    def raise_for_status(self):
        return self


@pytest.mark.parametrize("label", ["synthetic", "real"])
def test_only_synthetic_records_are_saved(tmp_path, monkeypatch, label):
    bodies = {
        "/api/forecast/latest": {"data_label": "synthetic"},
        "/api/scores": {"days": [{"data_label": label}]},
    }
    client = type("Client", (), {"get": lambda self, path: FakeAnswer(bodies[path])})
    monkeypatch.setattr(snapshot, "create_app", lambda record: None)
    monkeypatch.setattr(snapshot, "TestClient", lambda app: client())
    if label == "real":
        with pytest.raises(SystemExit, match="refusing"):
            snapshot.save(tmp_path, tmp_path / "out")
        assert not (tmp_path / "out").exists()
    else:
        snapshot.save(tmp_path, tmp_path / "out")
        assert json.loads((tmp_path / "out/api/scores").read_text()) == bodies["/api/scores"]
        assert not (tmp_path / "out/api/comparisons").exists()
