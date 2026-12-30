# Live record and service

**See it with synthetic data** (needs Docker): `docker compose -f infra/compose.yaml --profile demo up --build`, then
http://127.0.0.1:8000. Without Docker:

```
uv sync --group api
uv run python -m api.demo data/demo-record
npm ci --prefix web && npm run build --prefix web
CLOCKBREAK_RECORD_DIR=data/demo-record uv run uvicorn api.app:from_env --factory
```

The demo runs the real job with invented demand and a **simulated clock**, so its commit times prove nothing.

| Address | Answer |
|---|---|
| `/health` | 503 when the record can't be read |
| `/api/forecast/latest` | newest valid forecast, with its commit and MLflow run |
| `/api/scores?days=30` | newest scored day per region, averages per model, and files that failed the check |
| `/api/comparisons` | before/after backtests, newest first |
| `/metrics` | Prometheus |

**The hosted copy** has no service behind it. `python -m api.snapshot data/demo-record web/demo` saves these answers as files, from
synthetic records only, and Vercel runs `npm run build:demo` in `web/`.

## Starting the live forecasts (owner)
Off today. **Check the operators' terms first.** The record holds hourly operator data in two ways: each score file keeps the
real demand beside the forecast, and the "same hour last week" and "latest published day" forecasts are copies of real demand.
Step 3 would push that to GitHub, and the service would serve it. If the terms don't allow that, skip step 3 and keep the service
off the internet: then nothing outside this computer proves when a forecast was made. Or change the job first to store only errors
and a trained model's forecasts.


1. In `infra/live.env` change `CLOCKBREAK_UNSEAL=no` to `yes` and commit. That is the switch.
2. Schedule `bash infra/daily.sh` between 01:00 and 04:00 UTC, on the machine with Project A's staged data, after its
   download and parse. It uses `CLOCKBREAK_STAGED_DIR`.
3. Give `data/record` a remote (`git -C data/record remote add origin <this repo>`). The job then pushes the
   `live-record` branch. Protect that branch against force pushes on GitHub.

Then add the past-November chart: `uv run python -m api.daily compare --period nov-2025`, and `nov-2026 --unseal`. It holds error averages only.

The job refuses a day that has begun, a day whose inputs aren't final yet, any path that is or ever was in the record,
and mixing real with synthetic forecasts. There is no option to set the time.

## What proves a forecast came first
`python -m api.record data/record` checks, for every file: one commit added it and nothing touched it since;
`created_at` and the commit time are both before the day's first hour; and `created_at` isn't later than the commit.
Forecasts that fail are not scored or served, and `/api/scores` lists them.

**The limit:** both times come from the owner's computer, and git accepts any date. The outside evidence is the
`witness` workflow, which runs on GitHub each evening and fails unless the coming day's forecast is already pushed.
Its logs expire (90 days by default), so download them before then if the record matters later.

## Decision: no PostgreSQL
- **Needed:** store one small file a day, never change it, show when it was added.
- **Chosen:** a git repository of Parquet and JSON files. The service reads it into memory after each new commit.
- **Rejected:** PostgreSQL. Its rows can be edited by whoever runs it, so git would still be needed for the proof and
  the database would only hold a second copy that can disagree. There are no concurrent writers and no queries that
  need an index.
- **Change this when** there are many writers, or more history than fits in memory.
