# ClockBreak

Tests which electricity demand forecasts get worse when a region stops changing its clocks, and how fast they can be repaired.

BC and Alberta stopped in November 2026. Ontario, without its Northwest zone, did not and is the comparison. This isn't
for real grid operations.

**Site:** https://clockbreak.vercel.app, with the November 2025 scores below and a saved copy of the forecast page on invented data.
There are no live forecasts yet.

## What has been measured

**A simulated clock change on 13 past winters broke nothing.** LightGBM forecast about as well after it as before, so no repair
could be ranked. Feeding the model outdated clock rules did cost 0.04 to 0.19 points. The real November 2026 data is still sealed.

Average error (MAPE, %) in November 2025, an ordinary year. Lower is better.

| Model, told only the clock hour | BC | Alberta | Ontario without Northwest |
|---|---|---|---|
| Same hour last week | 4.62 | 1.97 | 4.80 |
| Chronos (pretrained) | 4.09 | 1.35 | 4.16 |
| LightGBM | 3.44 | 1.16 | 3.58 |
| Transformer (small, trained here) | 3.36 | 1.19 | 3.20 |

Ranges, commands, machine and dates: [docs/RESULTS.md](docs/RESULTS.md).

## How it works

```
Project A's demand history --> one door: only hours already published --> models --> scores before and after the change
                                                                            |
                               simulated clock change, repairs, alarm <-----+-----> daily forecast in git --> API, web page
```

1. Every model gets its data through one class, which hides anything not yet published at forecast time.
2. Each model comes in two forms: told only the clock hour, or also told about the sun and UTC.
3. The 2026 change in error is compared with every past November, because error always moves in November.

## Run it

Needs [uv](https://docs.astral.sh/uv/). One full run on synthetic data:

```
uv run python -m clockbreak.evaluate --model baselines.naive:SameHourLastWeek --period nov-2025 --data synthetic
```

- **Real data:** set `CLOCKBREAK_STAGED_DIR` to Project A's `data/staged` folder and drop `--data synthetic`.
- **Service and web page, on synthetic data:** `docker compose -f infra/compose.yaml --profile demo up --build`, then
  http://127.0.0.1:8000. Details: [api/README.md](api/README.md).
- **Browse runs:** `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`
- **GPU:** `uv sync --no-group cpu --extra cuda`, then `uv run --no-sync ...`. A plain `uv run` puts the CPU build back.

## Limits and what's not done

- The PyTorch model built from scratch: [docs/OWNER_TASK.md](docs/OWNER_TASK.md).
- The November 2026 comparison and the live daily forecasts.
- The daily job uses the two simple baselines so far. ONNX export is written, but no trained model has gone through it.
- The simulated change was tried on LightGBM, not on the Transformer or Chronos. It can't include people choosing new habits, so "nothing broke" may not hold for the real change.
- The alarm rang in 1 of 20 simulated winters, no more often than with no change. It hasn't been shown to detect anything.

## Tests

`uv sync --group baselines --group export --group api`, then `uv run --no-sync pytest`. They include a check that spoils
unpublished hours and fails if a forecast moves.

## More

[20 questions about the code](docs/DEFEND.md) · [decisions](docs/decisions/) · [contract](docs/CONTRACT.md) ·
[prior art](docs/PRIOR_ART.md)

Built with Python, PyTorch, LightGBM, Chronos, MLflow, ONNX, FastAPI, React, TypeScript and Docker.
