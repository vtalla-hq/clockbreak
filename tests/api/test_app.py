import json

import pandas as pd
import pytest

pytest.importorskip("fastapi", reason="needs `uv sync --group api`")

from fastapi.testclient import TestClient  # noqa: E402

from api import daily, record  # noqa: E402
from api.app import create_app  # noqa: E402
from api.demo import at  # noqa: E402

FILE = "forecasts/2026-12-10.parquet"
LATER = pd.Timestamp("2026-12-14 01:17", tz="UTC")


@pytest.fixture
def scored(one_forecast, open_data):
    with at(LATER):
        daily.score(one_forecast, open_data)
    return one_forecast


def test_forecast_scores_and_health(scored):
    client = TestClient(create_app(scored))
    head = record.git(scored, "rev-parse", "HEAD").strip()
    assert client.get("/health").json() == {"status": "ok", "record_commit": head, "latest_forecast": "2026-12-10"}

    latest = client.get("/api/forecast/latest").json()
    assert latest["data_label"] == "synthetic" and latest["model"] == "same-hour-last-week"
    assert {r["region"] for r in latest["regions"]} == {"BC", "AB", "ON_EX_NW"}
    assert all([h["local_hour"] for h in r["by_hour"]] == list(range(24)) for r in latest["regions"])
    assert latest["committed_at"] < min(r["window_start_utc"] for r in latest["regions"])

    scores = client.get("/api/scores").json()
    assert len(scores["latest"]) == 3 and len(scores["latest"][0]["by_hour"]) == 24
    assert {(s["region"], s["days"]) for s in scores["summary"]} == {("BC", 1), ("AB", 1), ("ON_EX_NW", 1)}
    assert len(scores["summary"]) == 6  # both models, so a loss to the baseline shows
    assert scores["rejected"] == []
    assert client.get("/api/scores?days=0").status_code == 422


def test_tampered_forecast_is_withdrawn_with_its_scores(scored):
    record.git(scored, "rm", "-q", FILE)
    record.git(scored, "commit", "-qm", "gone")
    client = TestClient(create_app(scored))
    assert client.get("/api/forecast/latest").status_code == 404
    scores = client.get("/api/scores").json()
    assert scores["days"] == [] and scores["rejected"][0]["file"] == FILE


def test_new_commits_are_picked_up(scored, monkeypatch):
    monkeypatch.setattr("api.app.CHECK_EVERY_S", 0)
    client = TestClient(create_app(scored))
    assert client.get("/api/comparisons").json() == []
    record.add(scored, {"comparisons/x.json": json.dumps({"change": "2025-11-02"}).encode()}, "c", replace=True)
    assert client.get("/api/comparisons").json() == [{"change": "2025-11-02"}]


def test_metrics(scored):
    client = TestClient(create_app(scored))
    client.get("/health")
    client.get("/no/such/page")
    text = client.get("/metrics").text
    assert 'clockbreak_requests_total{route="/health",status="200"} 1.0' in text
    assert 'route="other",status="404"' in text and "/no/such/page" not in text
    assert "clockbreak_rejected_files 0.0" in text
    assert 'clockbreak_latest_mape_percent{region="BC"}' in text


def test_missing_record_is_unhealthy_not_a_crash(tmp_path):
    client = TestClient(create_app(tmp_path / "none"))
    assert client.get("/health").status_code == 503
    assert client.get("/metrics").status_code == 200


def test_web_page_is_served_beside_the_api(scored, tmp_path):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<p>hello</p>")
    client = TestClient(create_app(scored, web))
    assert "hello" in client.get("/").text
    assert client.get("/health").status_code == 200
