"""Shared base: data, windows, features, the Forecaster interface and scoring. See docs/CONTRACT.md."""

import os
import zoneinfo

# Use the pinned tzdata package, never the machine's own copy. An older system copy would still
# send BC and Alberta back to standard time in November 2026 and silently ruin the experiment.
zoneinfo.reset_tzpath(to=[])

# Must be set before mlflow is imported: runs stay on this machine.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
