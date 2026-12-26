# ClockBreak

Tests which demand forecasts get worse when a region stops changing its clocks, and how fast they can be repaired.
BC and Alberta stopped in November 2026; Ontario (without its Northwest zone) did not and is the control.

Status: shared base and two simple baselines. No trained models yet, and no November 2026 results.

```
uv sync
uv run pytest
uv run python -m clockbreak.evaluate --model baselines.naive:SameHourLastWeek --period nov-2025 --data synthetic
```

For real data, set `CLOCKBREAK_STAGED_DIR` to Project A's `data/staged` folder and drop `--data synthetic`.
Browse runs with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

GPU: `uv sync --no-group cpu --extra cuda`, then use `uv run --no-sync ...`, because a plain `uv run` puts the
CPU build back.

- [Contract](docs/CONTRACT.md): splits, data lags, interfaces, who owns which folder
- [Owner's task](docs/OWNER_TASK.md): building the PyTorch model
- [Results](docs/RESULTS.md) and [prior art](docs/PRIOR_ART.md)

Not for real grid operations.
