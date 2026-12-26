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
