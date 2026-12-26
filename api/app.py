"""Read-only service over the live record.

    CLOCKBREAK_RECORD_DIR=data/demo-record uv run uvicorn api.app:from_env --factory

It serves only files that pass api.record.verify, and lists the ones that don't.
"""

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from clockbreak import predictions

from . import record as rec

CHECK_EVERY_S = 5


@dataclass(frozen=True)
class View:
    """Everything the pages need, worked out once per record commit."""

    head: str
    latest: dict | None
    scores: list[dict]  # newest day first
    rejected: list[dict]
    comparisons: list[dict]


def _forecast(path: Path, proof: rec.Proof) -> dict:
    df = predictions.read(path)
    first = df.iloc[0]  # the job writes the headline model first
    top = df[df["model"] == first["model"]]
    return {
        "window_date": path.stem, "data_label": first["data_label"], "model": first["model"],
        "run_id": first["run_id"], "created_at": top["created_at"].max().isoformat(),
        "commit": proof.commit, "committed_at": proof.committed_at.isoformat(),
        "regions": [
            {
                "region": region, "window_start_utc": part["target_start_utc"].min().isoformat(),
                "data_cutoff_utc": part["data_cutoff_utc"].iloc[0].isoformat(),
                "by_hour": [
                    {"local_hour": int(r.local_hour), "target_start_utc": r.target_start_utc.isoformat(),
                     "y_pred_mw": round(r.y_pred_mw, 1)}
                    for r in part.sort_values("step").itertuples()
                ],
            }
            for region, part in top.groupby("region", sort=False)
        ],
    }  # fmt: skip


def load_view(record: Path) -> View:
    head = rec.git(record, "rev-parse", "HEAD").strip()
    proofs = rec.verify(record)
    good = [path for path, proof in proofs.items() if proof.problem is None]
    forecasts = [p for p in good if p.startswith("forecasts/")]
    scores = [json.loads((record / p).read_text(encoding="utf-8")) for p in good if p.startswith("scores/")]
    # A score is only as good as the forecast it scored.
    scores = [s for s in scores if f"forecasts/{s['window_date']}.parquet" in forecasts]
    comparisons = [json.loads(p.read_text(encoding="utf-8")) for p in (record / "comparisons").glob("*.json")]
    return View(
        head,
        _forecast(record / forecasts[-1], proofs[forecasts[-1]]) if forecasts else None,
        sorted(scores, key=lambda s: s["window_date"], reverse=True),
        [{"file": path, "problem": proof.problem} for path, proof in proofs.items() if proof.problem],
        sorted(comparisons, key=lambda c: c["change"], reverse=True),
    )


class Store:
    """Reloads when the record gets a new commit; looks for one at most every CHECK_EVERY_S."""

    def __init__(self, record: Path):
        self.record, self._view, self._checked = record, None, 0.0
        self._lock = threading.Lock()

    def view(self) -> View:
        if self._view and time.monotonic() - self._checked < CHECK_EVERY_S:
            return self._view
        with self._lock:
            if not self._view or time.monotonic() - self._checked >= CHECK_EVERY_S:
                if not self._view or rec.git(self.record, "rev-parse", "HEAD").strip() != self._view.head:
                    self._view = load_view(self.record)
                self._checked = time.monotonic()
        return self._view


def _summary(scores: list[dict]) -> list[dict]:
    """Average of the daily errors per region and model, losses to the simple baseline included."""
    rows = [
        {"region": s["region"], "model": name, "mape": m["mape"], "mae_mw": m["mae_mw"], "headline": name == top}
        for s in scores
        for top in [s["headline_model"]]
        for name, m in s["models"].items()
    ]
    if not rows:
        return []
    g = pd.DataFrame(rows).groupby(["region", "model"], sort=False)
    out = g.agg(days=("mape", "size"), mape=("mape", "mean"), mae_mw=("mae_mw", "mean"), headline=("headline", "first"))
    return json.loads(out.reset_index().to_json(orient="records"))


def create_app(record: Path, web: Path | None = None) -> FastAPI:
    app = FastAPI(title="ClockBreak", description="Not for real grid operations.")
    app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5)
    store = Store(Path(record))
    registry = CollectorRegistry()
    requests = Counter("clockbreak_requests", "HTTP requests", ["route", "status"], registry=registry)
    seconds = Histogram("clockbreak_request_seconds", "Time to answer", ["route"], registry=registry)
    latest_day = Gauge("clockbreak_latest_forecast_day_seconds", "Newest valid forecast's day", registry=registry)
    rejected = Gauge("clockbreak_rejected_files", "Record files that fail verification", registry=registry)
    mape = Gauge("clockbreak_latest_mape_percent", "Error on the newest scored day", ["region"], registry=registry)

    def view() -> View:
        try:
            return store.view()
        except (RuntimeError, OSError, ValueError, KeyError) as e:
            raise HTTPException(503, "the forecast record can't be read") from e

    @app.middleware("http")
    async def measure(request: Request, call_next):
        began, status = time.perf_counter(), 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "other")  # never the raw path: unbounded labels
            requests.labels(route, status).inc()
            seconds.labels(route).observe(time.perf_counter() - began)

    @app.get("/health")
    def health():
        v = view()
        return {"status": "ok", "record_commit": v.head, "latest_forecast": v.latest and v.latest["window_date"]}

    @app.get("/api/forecast/latest")
    def latest_forecast():
        if (latest := view().latest) is None:
            raise HTTPException(404, "no forecast has been published yet")
        return JSONResponse(latest)  # plain JSON already: skips FastAPI's slow walk over every value

    @app.get("/api/scores")
    def scores(days: int = Query(30, ge=1, le=366)):
        """`latest` is the newest scored day of each region: BC's demand comes out two days after Alberta's."""
        v = view()
        newest: dict[str, dict] = {}
        for s in v.scores:
            newest.setdefault(s["region"], s)
        keep = sorted({s["window_date"] for s in v.scores}, reverse=True)[:days]
        recent = [s for s in v.scores if s["window_date"] in keep]
        body = {
            "latest": list(newest.values()),
            "summary": _summary(recent),
            "days": [{k: x for k, x in s.items() if k != "by_hour"} for s in recent],
            "rejected": v.rejected,
        }
        return JSONResponse(body)

    @app.get("/api/comparisons")
    def comparisons():
        return JSONResponse(view().comparisons)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        try:
            v = store.view()
        except (RuntimeError, OSError, ValueError, KeyError):
            v = None  # still report the request counts; /health says what is wrong
        if v:
            rejected.set(len(v.rejected))
            if v.latest:
                latest_day.set(pd.Timestamp(v.latest["window_date"], tz="UTC").timestamp())
            for s in reversed(v.scores):
                mape.labels(s["region"]).set(s["models"][s["headline_model"]]["mape"])
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    if web and web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True))
    return app


def from_env() -> FastAPI:
    root = Path(__file__).resolve().parents[1]
    return create_app(
        Path(os.environ.get("CLOCKBREAK_RECORD_DIR", root / "data" / "record")),
        Path(os.environ.get("CLOCKBREAK_WEB_DIR", root / "web" / "dist")),
    )
