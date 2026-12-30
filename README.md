# ClockBreak

When BC and Alberta stopped changing their clocks in November 2026, did forecasts of tomorrow's electricity demand get worse?

**No clear sign of it, but small damage would have been missed.** Forecast error moved no more than in ten ordinary Novembers. Those
years differ a lot from each other, so only a break of about 1.5 points in BC or 1 point in Alberta could have stood out.

**See it:** https://clockbreak.vercel.app

## Results

Rise in error (MAPE, percentage points) from the 28 days before 1 November to the 28 after, beyond the rise in Ontario, which did
change its clocks. Average of the three models trained here. Higher is worse.

| Region | 2026 | Ten ordinary Novembers | Rank, 1 = worst |
|---|---|---|---|
| BC | +0.49 (range -0.43 to +1.45) | -1.88 to +1.44 | 4 of 11 |
| Alberta | -0.74 (range -1.70 to +0.23) | -1.02 to +0.75 | 9 of 11 |

- **Repairs:** none can be said to help. 4 of 56 tries in BC and Alberta beat all ten ordinary winters, and chance alone would give
  about 5.
- **Sun and UTC as extra inputs:** no clear gain. For the PyTorch network, repeat runs differ more than the two input sets do.

Average error (MAPE, %) over January to October 2026 and November 2025. Lower is better.

| Model, told only the clock hour | BC | Alberta | Ontario | BC, Nov | Alberta, Nov | Ontario, Nov |
|---|---|---|---|---|---|---|
| Same hour last week | 4.77 | 3.15 | 7.06 | 4.62 | 1.97 | 4.80 |
| Same hour, latest published day | 5.25 | 2.34 | 7.34 | 4.82 | 1.80 | 5.50 |
| Chronos (pretrained) | 3.84 | 1.68 | 5.08 | 4.09 | 1.35 | 4.16 |
| LightGBM | 3.34 | 1.66 | 5.31 | 3.44 | 1.16 | 3.58 |
| Transformer | 3.11 | 1.52 | 4.84 | 3.36 | 1.19 | 3.20 |
| PyTorch network (temporal CNN) | 3.22 | 1.52 | 4.71 | 3.31 | 1.12 | 3.16 |

The last three had their settings picked on January to October 2026, so the first three columns flatter them. Every number, with its
command, machine and date: [docs/RESULTS.md](docs/RESULTS.md).

## Run it

Needs [uv](https://docs.astral.sh/uv/). One full run on invented data:

```
uv run python -m clockbreak.evaluate --model baselines.naive:SameHourLastWeek --period nov-2025 --data synthetic
```

- **Real data:** build it with [Last Clock Change](https://last-clock-change.vercel.app)'s pipeline, set `CLOCKBREAK_STAGED_DIR` to its
  `data/staged` folder and drop `--data synthetic`. No operator data is in this repo.
- **Service and page, on invented data:** `docker compose -f infra/compose.yaml --profile demo up --build`, then
  http://127.0.0.1:8000. Details: [api/README.md](api/README.md).
- **GPU:** `uv sync --no-group cpu --extra cuda`, then `uv run --no-sync ...`. A plain `uv run` puts the CPU build back.
- **Tests:** `uv sync --group baselines --group export --group api`, then `uv run --no-sync pytest`. One spoils every hour that wasn't
  published yet and fails if a forecast moves.

## How it works

```
Demand history --> one door: only hours already published --> models --> error before and after the change
                                                                |
                    simulated clock change, repairs, alarm <----+----> daily forecast in git --> API, web page
```

1. Every model gets its data through one class, which hides anything not yet published at forecast time.
2. Each model comes in two forms: told only the clock hour, or also told about the sun and UTC.
3. The 2026 change in error is compared with past Novembers, because error always moves in November.
4. [The rules for judging 2026](docs/decisions/06-judging-november-2026.md) and every model setting were committed before that data was opened.

## Limits

- One event, two regions, 28 days each side. With ten ordinary years, even the worst possible rank happens by chance 1 time in 11.
- No weather is used, so every model is worse than a real one would be. History holds final figures, not the first versions a live
  forecast would see.
- **No live forecasts yet.** The daily job is written and switched off. It uses the two simple baselines.
- Before the real data was opened, a simulated change on 13 past winters also broke nothing. It can't include people changing habits.
- The drift alarm rang in 1 of 20 simulated winters, no more often than with no change. It hasn't been shown to detect anything.
- Not for real grid operations.

## How this was made

Claude Code agents did most of the work: the harness, the models including the PyTorch network, the tests, the page and these documents.
The owner chose the question and directed them. Agents that hadn't written the code reviewed it.

## More

[Questions about the code](docs/DEFEND.md) · [walkthrough of the PyTorch model](docs/OWNER_TASK.md) · [decisions](docs/decisions/) ·
[contract](docs/CONTRACT.md) · [prior art](docs/PRIOR_ART.md)
