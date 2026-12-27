# Results

## Baselines, November 2025 (a normal year: every region changed its clocks)
Real data (`data_version` 5eb222bd8b34), no weather, 5 October to 30 November 2025, 1,368 hours per region.
Run 2026-12-26 on Windows 11, CPU:

```
uv run python -m clockbreak.evaluate --model baselines.naive:SameHourYesterday --period nov-2025
uv run python -m clockbreak.evaluate --model baselines.naive:SameHourLastWeek --period nov-2025
```

MAPE in percent, with 95% block-bootstrap ranges.

| Region | Same hour, latest published day | Same hour last week |
|---|---|---|
| BC | 4.82 [4.22, 5.45] | 4.62 [3.66, 5.76] |
| Alberta | 1.80 [1.66, 1.95] | 1.97 [1.60, 2.45] |
| Ontario without Northwest | 5.50 [4.79, 6.44] | 4.80 [3.80, 6.14] |
| MLflow run | fb424f8d35054768b2d76bb42a11f6a5 | f7cda5e4cf444f37aff5c8778e7a9153 |

**Warning for the main comparison.** In this normal year BC's error change around the clock change, minus Ontario's,
was already +2.09 points [0.70, 3.76] for the first baseline. The range leaves out zero although nothing unusual
happened. A 2026 range that leaves out zero is therefore not evidence by itself; compare it with past Novembers.

MLflow runs are stored locally and aren't in git. No November 2026 score has been computed.

<!-- models:start -->
## Trained and pretrained models

Real data (`data_version` 5eb222bd8b34), no weather. Run 2026-12-26 to 2026-12-27 UTC on Windows 11, NVIDIA GeForce RTX 3060, from commits 016237d, 0522c40, 1e575ca, 9a7ddf3, a46257f, e705ccb, ec0bf55. Written by `python -m baselines.report`; the run commands, ranges, seeds, all ten past Novembers, losses, limits and MLflow runs are in [RESULTS_MODELS.md](RESULTS_MODELS.md).

MAPE in percent, mean over seeds. Settings were picked on the 2026 period, so those three columns are flattering for LightGBM and the Transformer.

| Model | Inputs | Jan-Oct 2026: BC | Jan-Oct 2026: Alberta | Jan-Oct 2026: Ontario without NW | Nov 2025: BC | Nov 2025: Alberta | Nov 2025: Ontario without NW |
|---|---|---|---|---|---|---|---|
| same-hour-yesterday | past demand only | 5.25 | 2.34 | 7.34 | 4.82 | 1.80 | 5.50 |
| same-hour-last-week | past demand only | 4.77 | 3.15 | 7.06 | 4.62 | 1.97 | 4.80 |
| lightgbm | clock | 3.34 | 1.66 | 5.31 | 3.44 | 1.16 | 3.58 |
| lightgbm | clock + sun + UTC | 3.33 | 1.66 | 5.28 | 3.48 | 1.18 | 3.60 |
| chronos-3-mini | clock | 3.84 | 1.68 | 5.08 | 4.09 | 1.35 | 4.16 |
| chronos-3-mini | clock + sun + UTC | 3.84 | 1.69 | 5.08 | 4.09 | 1.36 | 4.12 |
| chronos-3-mini-history-only | past demand only | 3.76 | 1.72 | 5.10 | 4.04 | 1.38 | 3.98 |

Losses to a simple baseline: 0 of 360 comparisons.

**Not finished: 29 planned runs.**

<!-- models:end -->
