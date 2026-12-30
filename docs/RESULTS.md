# Results

## The real change of 1 November 2026
Copied by hand from [RESULTS_2026.md](RESULTS_2026.md), which has every table and the commands. Models run on 2026-12-29 from commit
ed2837b, Windows 11, RTX 3060. Rules, committed before the data was opened: [decisions/06](decisions/06-judging-november-2026.md).
A new agent recalculated these numbers with its own code and got the same.

**No clear sign that forecasts broke, and no proof that they didn't.** Rise in error (points of MAPE) from the 28 days before to the 28
after, beyond Ontario's rise. Average of LightGBM, the Transformer and the PyTorch network, told only the clock hour.

| Region | 2026 | Ten ordinary Novembers | Rank, 1 = worst |
|---|---|---|---|
| BC | +0.49 [-0.43, +1.45] | -1.88 to +1.44 | 4 of 11 |
| Alberta | -0.74 [-1.70, +0.23] | -1.02 to +0.75 | 9 of 11 |

- **Too noisy for small damage.** To stand out from ten ordinary years, a break had to be about 1.5 points in BC or 1 point in Alberta
  above a typical year. Anything smaller would go unseen.
- **Repairs:** 4 of 56 tries in BC and Alberta gained more than in any of ten ordinary winters. Chance alone would give about 5.
  So no repair can be said to help, and no "percent recovered" is given.
- **Gap in the data:** 24 hours of Ontario demand are missing around 31 October 2016, so that year's "before" side is a day short there.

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

MLflow runs are stored locally and aren't in git.

<!-- models:start -->
## Trained and pretrained models

Real data (`data_version` 5eb222bd8b34), no weather. Run 2026-12-26 to 2026-12-29 UTC on Windows 11, NVIDIA GeForce RTX 3060, from commits 016237d, 0522c40, 0b8f1d0, 10854f9, 1e575ca, 2314c7e, 56c074f, 6ea4d99, 9a7ddf3, a3eadf7, a46257f, d78efb6, e459f0f, e605e1c, e705ccb, e763f1d, ea8ddde, ec0bf55. Written by `python -m baselines.report`; the run commands, ranges, seeds, all ten past Novembers, losses, limits and MLflow runs are in [RESULTS_MODELS.md](RESULTS_MODELS.md).

MAPE in percent, mean over seeds. Settings were picked on the 2026 period, so those three columns are flattering for LightGBM, the Transformer and scratch-net.

| Model | Inputs | Jan-Oct 2026: BC | Jan-Oct 2026: Alberta | Jan-Oct 2026: Ontario without NW | Nov 2025: BC | Nov 2025: Alberta | Nov 2025: Ontario without NW |
|---|---|---|---|---|---|---|---|
| same-hour-yesterday | past demand only | 5.25 | 2.34 | 7.34 | 4.82 | 1.80 | 5.50 |
| same-hour-last-week | past demand only | 4.77 | 3.15 | 7.06 | 4.62 | 1.97 | 4.80 |
| lightgbm | clock | 3.34 | 1.66 | 5.31 | 3.44 | 1.16 | 3.58 |
| lightgbm | clock + sun + UTC | 3.33 | 1.66 | 5.28 | 3.48 | 1.18 | 3.60 |
| transformer | clock | 3.11 | 1.52 | 4.84 | 3.36 | 1.19 | 3.20 |
| transformer | clock + sun + UTC | 3.11 | 1.51 | 4.79 | 3.42 | 1.21 | 3.22 |
| scratch-net | clock | 3.22 | 1.52 | 4.71 | 3.31 | 1.12 | 3.16 |
| scratch-net | clock + sun + UTC | 3.19 | 1.51 | 4.73 | 3.31 | 1.10 | 3.17 |
| chronos-3-mini | clock | 3.84 | 1.68 | 5.08 | 4.09 | 1.35 | 4.16 |
| chronos-3-mini | clock + sun + UTC | 3.84 | 1.69 | 5.08 | 4.09 | 1.36 | 4.12 |
| chronos-3-mini-history-only | past demand only | 3.76 | 1.72 | 5.10 | 4.04 | 1.38 | 3.98 |

Losses to a simple baseline: 0 of 594 comparisons.

<!-- models:end -->

## Simulated clock changes, repairs and the drift alarm
Full tables, ranges, commands and MLflow runs: [RESULTS_ADAPT.md](RESULTS_ADAPT.md). Real demand from past winters
(`data_version` 5eb222bd8b34), Windows 11, Ryzen 7 5800X, CPU. Runs of 2026-12-26 (commit 016237d; naive November
tables c8be991) and 2026-12-27 (sun and UTC inputs, e763f1d).

**The simulated change broke nothing, so no repair could be ranked.** SIMULATED means past winters altered to look as if
BC and Alberta had skipped the fall-back. It never happened, and it says nothing yet about November 2026.

- **Damage:** over 13 simulated winters LightGBM got no clearly worse in any period after the change, with or without sun
  and UTC inputs. In BC's first three days, with clock inputs, it did better by 0.20 points [0.05, 0.37].
- **Likely reason:** next to the same clock hour, simulated demand differs from real demand by 0.87% in BC and 0.52% in
  Alberta on average. The model knows the clock hour and sees recent demand, so little is new to it.
- **Repairs:** retraining and reweighting made no consistent difference with 3, 7, 14 or 28 days of data. Shifting the
  clock input by an hour made errors worse in every case, by 0.04 to 0.19 points for LightGBM. Last-layer tuning was
  only tried on a small stand-in network and gained nothing clear. No "percent recovered" is given, because there was no
  clear damage to recover.
- **What does cost something: outdated clock rules.** That failed repair feeds the model the clock BC and Alberta would
  have had if they had still fallen back, which is what software with old time zone data computes. So in this simulation
  the same 0.04 to 0.19 points is the price of not updating the rules, and no other repair clearly added to that.
- **Drift alarm:** 0.60 (Alberta) and 1.09 (BC) false alarms per normal year, against a target of at most 1. It rang
  within 28 days in 0 of 10 simulated Alberta winters and 1 of 10 in BC, and equally often when nothing had changed. So
  no detection delay can be claimed for this simulated change.
- **Normal years vary a lot:** in real past Novembers, LightGBM's BC jump minus Ontario's ran from -2.25 to +1.55 points
  (2016-2025), and from -2.32 to +5.49 for the weekly baseline (2010-2025). A 2026 value inside those limits is not
  evidence of a break.

The simulation can't capture people changing their habits, and its size rests on a fitted split between habit and sun.
