"""Save the service's answers as files, so the web page can be hosted without a server.

    uv run --group api python -m api.snapshot data/demo-record web/demo

It takes synthetic records only: a saved page can't show that a real forecast is out of date.
"""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

from .app import create_app

PATHS = ["/api/forecast/latest", "/api/scores", "/api/comparisons"]


def save(record: Path, out: Path) -> None:
    client = TestClient(create_app(record))
    answers = {path: client.get(path).raise_for_status() for path in PATHS}
    labels = {answers[PATHS[0]].json()["data_label"]}
    labels |= {row["data_label"] for row in answers["/api/scores"].json()["days"] + answers["/api/comparisons"].json()}
    if labels != {"synthetic"}:
        raise SystemExit(f"refusing to save {sorted(labels)} data; only synthetic records can be saved")
    for path, answer in answers.items():
        file = out / path.lstrip("/")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(answer.text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    save(Path(sys.argv[1]), Path(sys.argv[2]))
