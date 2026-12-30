# Contract

Code wins if this file and `src/clockbreak/config.py` ever disagree; fix the file.

## The seal
Project A forbade looking at November 2026 demand levels before its main regression was run. That regression is done, and this repo
opened the data on 29 December 2026 ([the rules and the record](decisions/06-judging-november-2026.md)). The switch stays, so nothing
reads those months by accident.
- `load_demand()` drops demand from local 1 November 2026 on. **Never read `load.parquet` directly.**
- `--unseal` (or `load_demand(unseal=True)`) turns that off. Only the owner decides to use it, after that
  regression. The run is then tagged `unsealed=True`. Tests use it on synthetic data only.
- **Live forecasts are affected too.** A forecast for December 2026 needs recent demand as input and shows its
  level. The daily job can't publish until the owner unseals.

## Data
Input: Project A's staged Parquet, in the folder named by `CLOCKBREAK_STAGED_DIR`. Format: that repo's
`docs/CONTRACT.md`. `--data synthetic` uses invented data in the same format; runs are labelled `synthetic`,
and the loader refuses a file that mixes the two.

| Region | Demand | Clock | Usable after the hour ends |
|---|---|---|---|
| `BC` | BC Hydro | `America/Vancouver` | 48 h |
| `AB` | AESO internal load | `America/Edmonton` | 2 h |
| `ON_EX_NW` | Ontario demand minus the Northwest zone | `America/Toronto` | 24 h |

**Where the lags come from:** the timestamps in one download, 2026-12-26 08:37 UTC, rounded up.
- BC's newest hour ended 23 Dec 24:00 local, 49.6 h earlier. The next day's data (25.6 h old) wasn't out.
- Ontario's zonal file was made at 08:00 on 25 Dec and ended with 24 Dec.
- Alberta's newest hour had ended 37 minutes earlier.

One snapshot, taken over Christmas. BC may be slower on other weekends. Measure it from Project A's repeated
downloads before quoting live scores. Lags are logged with each run.

**Known optimism:** history holds the operators' final figures. A real forecast sees first versions, which may be
revised later. Unequal lags also mean BC's error isn't comparable with Alberta's in level; compare changes.

## Forecast timing
- One window per region and **local day**: 24 hours from local midnight, issued 6 hours before it (18:00).
- Newest demand allowed: issue time minus the region's lag.
- Windows start at local midnight, not at a fixed UTC hour. Otherwise position in the window would tell a
  clock-only model the UTC hour, and the main comparison would be spoiled.
- On a 25-hour day the last hour isn't forecast. On a 23-hour day the 24th step is the next day's midnight,
  so it isn't scored.

## Splits (by window date)
| Use | Dates |
|---|---|
| Train | 1 Jan 2007 to 31 Dec 2025 |
| Tune | 1 Jan to 31 Oct 2026 |
| Test, frozen | from 1 Nov 2026; later weeks are appended |

`--period` accepts `tune`, `test` (sealed), and `nov-YYYY`: 28 days each side of that year's first Sunday in
November, trained through the previous year and tuned on January to early October. `nov-2026` (sealed) has the
same design as the past ones, so jumps compare like for like. The change day is left out of the jump.

Training windows are kept only if all their demand was published by the first forecast's issue time.

## Features
| Set | Contents |
|---|---|
| `clock` | local hour, weekday, weekend, holiday, day of year, region |
| `clock_sun` | the same plus sun height, whether it's rising, and UTC hour |

Both sets see the same past demand. `weather="none"` is the honest default. `weather="actual_optimistic"` adds the
temperature that really happened, which no real forecast has: every score, chart and table using it must say
**optimistic**. Archived weather forecasts aren't available here.

## Code interfaces
**`clockbreak.windows.build_windows(data, first_day, last_day, ...)` -> `WindowSet`**. The only door to demand.
- `history(i)`: 336 h of MW and features, ending at the last published hour. May contain NaN.
- `future_x(i)`: 24 x F. `target(i)`, `targets()`: MW, hidden while predicting.
- `lagged(days)`: same wall-clock hour, NaN if unpublished. `tabular()`: one row per target hour, for trees.
- `feature_tz={"BC": "America/Los_Angeles", "AB": "America/Denver"}` keeps the old clock rule in the inputs:
  the "shift the clock by an hour" repair.
- Never touch names starting with `_`.

**`clockbreak.forecaster.Forecaster`**: `name`, `__init__(feature_set, weather, seed)`, `fit(train, tune)`,
`predict(windows) -> (n, 24)` MW with no NaN, `save(folder)`, `load(folder)`. A forecast must not depend on which
other windows are in the call. `tune` is None for `--period tune`.

**Scoring:** `python -m clockbreak.evaluate --model package.module:Class --period nov-2025`. Nothing to register.
Each run repeats the leak check on up to 3 windows per region and fails if a forecast moves.
`clockbreak.leakage.check_forecaster` is the same check for your own tests.

## Prediction file
`data/predictions/<mlflow run id>.parquet`, not committed, also saved as an MLflow artifact. Columns and types:
`src/clockbreak/predictions.py`. Use its `predict`, `write` and `read`, which validate.

`run_id, model, feature_set, weather, data_label, data_version, scenario, adapt_method, adapt_days, region,
window_date, issue_utc, data_cutoff_utc, target_start_utc, step, local_hour, y_pred_mw, created_at`

- `created_at` is when the forecast was really computed. `published_ahead()` is true only if that was before the
  window's first hour. Only those rows count towards the live record. Never edit or backfill them.
- `scenario` is `real`, or `simulated:<what>` for a simulated clock change.
- Actual demand is never stored in this file.

## Scores
- MAPE (%) and MAE (MW) per region, and both by real local hour.
- `jump` = MAPE after minus before the change. `jump_minus_ontario` = that minus Ontario's.
- Ranges: 95% block bootstrap, 2,000 draws of 7-day blocks. Models and regions share the resampled days, so
  subtract `bootstrap_means` results for a paired range. 28 days is only four blocks: treat ranges as rough.
- Every published number names its MLflow run. Report losses to the baselines too.

## Who owns what
| Path | Owner |
|---|---|
| `src/clockbreak/`, `src/baselines/naive.py`, `docs/CONTRACT.md`, `pyproject.toml`, `uv.lock`, `tests/*.py` now present | lead |
| `src/baselines/` (rest), `tests/baselines/` | baselines |
| `src/adapt/`, `tests/adapt/` | adapt |
| `src/model/`, `tests/model/` | model |
| `src/transformer/`, `tests/transformer/` | transformer |
| `src/clockbreak/export/`, `api/`, `tests/export/`, `tests/api/` | serving |
| `web/` | web |
| `infra/`, `.github/` | ops |

Dependencies are already locked in groups: `uv sync --group baselines` (LightGBM), `--group export` (ONNX),
`--group api` (FastAPI). Need another? Ask the lead.
