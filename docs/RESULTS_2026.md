# Results: the real change of 1 November 2026

Written by `python -m adapt.real_change --unseal`. Don't edit by hand. The rules were committed before November 2026 was opened: [decisions/06](decisions/06-judging-november-2026.md).

Real data, `data_version` d0cf2ef3d373 with November 2026 opened. Runs of 2026-12-29 to 2026-12-30 UTC on Windows 11, NVIDIA GeForce RTX 3060, from commits ed2837b.

```
# with CLOCKBREAK_STAGED_DIR set, after `final` for every model (see RESULTS_MODELS.md)
python -m baselines.run_models change --unseal --model <each model>
S='{"learning_rate":0.1,"chunk":100,"max_chunks":4}'
for f in clock clock_sun; do  # 2016-2025: RESULTS_ADAPT.md
  python -m adapt.experiment repair --unseal --years 2026 --train-years 5 --feature-set $f --model baselines.gbm:LightGBMForecaster --settings "$S"
done
N='--train-years 5 --model model.forecaster:ScratchForecaster'
python -m adapt.experiment repair --real-only --years 2016-2025 $N
python -m adapt.experiment repair --unseal --years 2026 $N
python -m adapt.real_change --unseal
```

All numbers are points of MAPE. A rise is the 28 days after 1 November against the 28 before. "Beyond Ontario" takes off Ontario's rise. Ranges are 95%, from resampled weeks, and rough: 28 days is four blocks.

## 1. Did forecasts get worse?

The three models trained here, told only the clock hour, averaged.

| Region | Rise beyond Ontario, 2026 | Range | Ten ordinary Novembers | Rank, 1 = worst | Verdict |
|---|---|---|---|---|---|
| BC | +0.49 | [-0.43, +1.45] | -1.88 to +1.44 | 4 of 11 | within ordinary Novembers |
| Alberta | -0.74 | [-1.70, +0.23] | -1.02 to +0.75 | 9 of 11 | within ordinary Novembers |

"Within ordinary Novembers" does not mean nothing broke: real damage smaller than the usual swing between years would look the same. "Worse than in any" is not proof either: with ten years to compare, chance alone puts a region on top 1 time in 11. Model settings were chosen on January to October 2026, which includes the 28 days before the change, so 2026's rise may look slightly too big.

Every year. The first three columns are plain rises, before taking off Ontario's.

| Year | BC | Alberta | Ontario without NW | BC beyond Ontario | Alberta beyond Ontario |
|---|---|---|---|---|---|
| 2016 | +0.30 | +0.11 | +0.26 | +0.04 | -0.15 |
| 2017 | -0.50 | -0.02 | +0.65 | -1.15 | -0.67 |
| 2018 | +0.63 | +0.15 | -0.13 | +0.76 | +0.29 |
| 2019 | +0.49 | +0.15 | +0.93 | -0.44 | -0.78 |
| 2020 | -0.74 | +0.09 | +1.11 | -1.85 | -1.02 |
| 2021 | +1.01 | +0.56 | -0.20 | +1.21 | +0.75 |
| 2022 | +2.02 | +0.21 | +0.59 | +1.44 | -0.37 |
| 2023 | -1.15 | +0.15 | +0.73 | -1.88 | -0.58 |
| 2024 | +0.02 | +0.06 | +0.10 | -0.09 | -0.04 |
| 2025 | -0.44 | -0.02 | -0.65 | +0.21 | +0.63 |
| 2026 | +1.00 | -0.23 | +0.51 | +0.49 | -0.74 |

### Side numbers, not used for the verdict

Many are shown, so some will look unusual by chance.

First 7 days after the change alone, rise beyond Ontario:

| Region | 2026 | Ten ordinary Novembers | Rank, 1 = worst |
|---|---|---|---|
| BC | +0.79 | -2.27 to +2.06 | 2 of 11 |
| Alberta | +0.08 | -1.45 to +0.89 | 4 of 11 |

Each model alone, rise beyond Ontario:

| Model | Inputs | Region | 2026 | Ten ordinary Novembers | Rank, 1 = worst |
|---|---|---|---|---|---|
| same-hour-yesterday | past demand only | BC | +1.38 | -2.41 to +2.92 | 5 of 11 |
| same-hour-yesterday | past demand only | Alberta | -0.02 | -1.18 to +2.60 | 10 of 11 |
| same-hour-last-week | past demand only | BC | +0.40 | -2.32 to +2.51 | 7 of 11 |
| same-hour-last-week | past demand only | Alberta | -2.19 | -1.95 to +1.48 | 11 of 11 |
| lightgbm | clock | BC | +0.65 | -2.23 to +1.52 | 4 of 11 |
| lightgbm | clock | Alberta | -0.52 | -1.31 to +0.83 | 7 of 11 |
| lightgbm | clock + sun + UTC | BC | +0.73 | -2.34 to +1.44 | 4 of 11 |
| lightgbm | clock + sun + UTC | Alberta | -0.48 | -1.35 to +0.83 | 7 of 11 |
| transformer | clock | BC | +0.24 | -1.72 to +1.47 | 5 of 11 |
| transformer | clock | Alberta | -1.00 | -0.81 to +0.87 | 11 of 11 |
| transformer | clock + sun + UTC | BC | +0.13 | -1.79 to +1.48 | 5 of 11 |
| transformer | clock + sun + UTC | Alberta | -0.87 | -0.98 to +0.73 | 10 of 11 |
| scratch-net | clock | BC | +0.59 | -2.21 to +1.32 | 4 of 11 |
| scratch-net | clock | Alberta | -0.70 | -1.13 to +0.58 | 9 of 11 |
| scratch-net | clock + sun + UTC | BC | +0.34 | -2.11 to +1.18 | 4 of 11 |
| scratch-net | clock + sun + UTC | Alberta | -0.99 | -1.13 to +0.70 | 10 of 11 |
| chronos-3-mini | clock | BC | +1.12 | -2.27 to +2.41 | 4 of 11 |
| chronos-3-mini | clock | Alberta | -1.14 | -0.98 to +1.15 | 11 of 11 |
| chronos-3-mini | clock + sun + UTC | BC | +0.95 | -2.30 to +2.36 | 5 of 11 |
| chronos-3-mini | clock + sun + UTC | Alberta | -1.18 | -0.91 to +1.06 | 11 of 11 |
| chronos-3-mini-history-only | past demand only | BC | +0.87 | -2.50 to +2.10 | 5 of 11 |
| chronos-3-mini-history-only | past demand only | Alberta | -1.28 | -1.03 to +0.98 | 11 of 11 |

Average error in the 28 days before and after, 2026:

| Model | Inputs | BC | Alberta | Ontario without NW |
|---|---|---|---|---|
| same-hour-yesterday | past demand only | 3.86 → 4.90 | 1.96 → 1.60 | 5.87 → 5.53 |
| same-hour-last-week | past demand only | 3.85 → 5.54 | 2.62 → 1.72 | 3.90 → 5.19 |
| lightgbm | clock | 2.66 → 3.60 | 1.34 → 1.12 | 2.95 → 3.25 |
| lightgbm | clock + sun + UTC | 2.65 → 3.65 | 1.34 → 1.13 | 2.94 → 3.22 |
| transformer | clock | 2.68 → 3.70 | 1.29 → 1.06 | 2.57 → 3.35 |
| transformer | clock + sun + UTC | 2.72 → 3.51 | 1.27 → 1.06 | 2.79 → 3.45 |
| scratch-net | clock | 2.71 → 3.74 | 1.28 → 1.03 | 3.04 → 3.49 |
| scratch-net | clock + sun + UTC | 2.63 → 3.65 | 1.27 → 0.97 | 2.77 → 3.46 |
| chronos-3-mini | clock | 3.02 → 4.78 | 1.56 → 1.07 | 2.86 → 3.51 |
| chronos-3-mini | clock + sun + UTC | 3.06 → 4.71 | 1.56 → 1.07 | 2.83 → 3.52 |
| chronos-3-mini-history-only | past demand only | 2.99 → 4.65 | 1.63 → 1.14 | 2.84 → 3.63 |

Each hour of the day, rise beyond Ontario, the three models averaged:

| Local hour | BC: 2026 | BC: ordinary | BC: rank | Alberta: 2026 | Alberta: ordinary | Alberta: rank |
|---|---|---|---|---|---|---|
| 00:00 | +0.32 | -2.62 to +0.97 | 3 of 11 | -1.16 | -1.80 to +0.17 | 9 of 11 |
| 01:00 | +0.33 | -2.61 to +1.14 | 3 of 11 | -1.36 | -1.99 to +0.25 | 10 of 11 |
| 02:00 | +0.46 | -2.67 to +1.24 | 3 of 11 | -0.94 | -2.06 to +0.52 | 5 of 11 |
| 03:00 | +0.64 | -2.37 to +1.84 | 2 of 11 | -0.97 | -2.14 to +0.34 | 6 of 11 |
| 04:00 | +0.44 | -2.46 to +2.22 | 3 of 11 | -1.19 | -1.82 to +0.44 | 8 of 11 |
| 05:00 | +0.68 | -2.57 to +1.85 | 3 of 11 | -0.95 | -1.65 to +0.49 | 6 of 11 |
| 06:00 | +1.18 | -2.63 to +1.80 | 2 of 11 | -0.70 | -1.53 to +0.93 | 7 of 11 |
| 07:00 | +1.00 | -2.36 to +1.96 | 3 of 11 | -0.95 | -1.12 to +0.60 | 8 of 11 |
| 08:00 | +0.09 | -2.41 to +2.29 | 5 of 11 | -1.62 | -1.42 to +1.06 | 11 of 11 |
| 09:00 | -0.37 | -2.68 to +1.93 | 8 of 11 | -1.63 | -1.63 to +1.33 | 11 of 11 |
| 10:00 | -0.08 | -2.84 to +2.11 | 6 of 11 | -1.34 | -1.64 to +1.50 | 10 of 11 |
| 11:00 | +0.33 | -2.70 to +2.15 | 5 of 11 | -0.37 | -1.56 to +1.78 | 9 of 11 |
| 12:00 | -0.04 | -2.41 to +2.15 | 7 of 11 | -0.41 | -1.46 to +1.69 | 8 of 11 |
| 13:00 | +0.09 | -1.68 to +2.27 | 7 of 11 | -0.22 | -1.11 to +1.82 | 8 of 11 |
| 14:00 | +0.10 | -1.06 to +2.24 | 7 of 11 | +0.07 | -0.93 to +2.29 | 7 of 11 |
| 15:00 | +0.47 | -0.77 to +2.44 | 8 of 11 | +0.39 | -0.87 to +2.39 | 8 of 11 |
| 16:00 | +1.56 | -1.31 to +1.76 | 2 of 11 | +0.72 | -0.40 to +2.73 | 6 of 11 |
| 17:00 | +1.09 | -1.82 to +1.34 | 2 of 11 | +0.38 | -1.24 to +2.10 | 4 of 11 |
| 18:00 | +0.51 | -1.91 to +0.74 | 4 of 11 | -0.28 | -1.15 to +1.14 | 5 of 11 |
| 19:00 | +0.47 | -2.02 to +1.11 | 4 of 11 | -0.69 | -1.34 to +0.84 | 8 of 11 |
| 20:00 | +0.62 | -1.98 to +1.43 | 3 of 11 | -0.85 | -1.01 to +0.75 | 9 of 11 |
| 21:00 | +0.88 | -1.99 to +1.79 | 3 of 11 | -0.86 | -1.29 to +0.58 | 9 of 11 |
| 22:00 | +0.63 | -2.34 to +1.60 | 3 of 11 | -1.26 | -1.89 to +0.39 | 9 of 11 |
| 23:00 | +0.38 | -2.28 to +1.63 | 3 of 11 | -1.50 | -2.09 to +0.60 | 9 of 11 |

## 2. Which repair helped?

Points of MAPE gained over doing nothing, in the 14 days after each repair could go into use. In brackets: the lowest and highest gain of the same repair in ten ordinary winters. Bold: above all ten.

### lightgbm, clock inputs

| Region | Repair | 3 days | 7 days | 14 days | 28 days |
|---|---|---|---|---|---|
| BC | retrain | -0.11 (-0.11 to +0.18) | +0.06 (-0.09 to +0.21) | -0.19 (-0.20 to +0.10) | +0.00 (-0.07 to +0.24) |
| BC | shift clock input 1 h | -0.10, range [-0.23, +0.03] | -0.02, range [-0.10, +0.05] | -0.03, range [-0.07, +0.01] | -0.07, range [-0.12, -0.03] |
| BC | reweight recent days | +0.01 (-0.24 to +0.50) | -0.04 (-0.24 to +0.69) | -0.44 (-0.35 to +0.18) | -0.18 (-0.42 to +0.23) |
| Alberta | retrain | +0.03 (-0.10 to +0.11) | +0.03 (-0.09 to +0.04) | -0.01 (-0.11 to +0.07) | +0.03 (-0.10 to +0.12) |
| Alberta | shift clock input 1 h | -0.09, range [-0.13, -0.05] | -0.07, range [-0.09, -0.04] | -0.03, range [-0.07, +0.00] | -0.09, range [-0.11, -0.08] |
| Alberta | reweight recent days | +0.03 (-0.11 to +0.05) | -0.02 (-0.15 to +0.15) | -0.06 (-0.18 to +0.10) | +0.01 (-0.08 to +0.07) |
| Ontario without NW | retrain | +0.01 (-0.24 to +0.40) | +0.01 (-0.07 to +0.32) | -0.09 (-0.13 to +0.20) | +0.05 (-0.11 to +0.36) |
| Ontario without NW | shift clock input 1 h | +0.00, range [+0.00, +0.00] | +0.00, range [+0.00, +0.00] | +0.00, range [+0.00, +0.00] | +0.00, range [+0.00, +0.00] |
| Ontario without NW | reweight recent days | -0.07 (-0.29 to +0.18) | -0.17 (-0.30 to +0.23) | -0.10 (-0.25 to +0.20) | +0.13 (-0.36 to +0.23) |

### lightgbm, clock + sun + UTC inputs

| Region | Repair | 3 days | 7 days | 14 days | 28 days |
|---|---|---|---|---|---|
| BC | retrain | +0.07 (-0.16 to +0.12) | **+0.26** (-0.22 to +0.18) | -0.03 (-0.33 to +0.12) | +0.09 (-0.20 to +0.25) |
| BC | shift clock input 1 h | -0.08, range [-0.19, +0.03] | -0.01, range [-0.10, +0.08] | +0.03, range [-0.02, +0.07] | -0.04, range [-0.09, +0.01] |
| BC | reweight recent days | -0.03 (-0.62 to +0.46) | -0.10 (-0.39 to +0.47) | -0.20 (-0.56 to +0.19) | +0.03 (-0.26 to +0.16) |
| Alberta | retrain | -0.03 (-0.07 to +0.04) | -0.03 (-0.06 to +0.05) | -0.07 (-0.18 to +0.08) | +0.03 (-0.09 to +0.10) |
| Alberta | shift clock input 1 h | -0.05, range [-0.08, -0.02] | -0.05, range [-0.09, -0.01] | -0.04, range [-0.08, +0.00] | -0.05, range [-0.08, -0.01] |
| Alberta | reweight recent days | -0.03 (-0.12 to +0.07) | -0.08 (-0.11 to +0.10) | +0.03 (-0.08 to +0.04) | -0.00 (-0.03 to +0.10) |
| Ontario without NW | retrain | +0.00 (-0.14 to +0.14) | -0.06 (-0.22 to +0.15) | -0.06 (-0.25 to +0.20) | +0.13 (-0.11 to +0.30) |
| Ontario without NW | shift clock input 1 h | +0.00, range [+0.00, +0.00] | +0.00, range [+0.00, +0.00] | +0.00, range [+0.00, +0.00] | +0.00, range [+0.00, +0.00] |
| Ontario without NW | reweight recent days | -0.13 (-0.28 to +0.11) | -0.28 (-0.32 to +0.17) | -0.08 (-0.30 to +0.17) | +0.16 (-0.34 to +0.34) |

### scratch-net, clock inputs

| Region | Repair | 3 days | 7 days | 14 days | 28 days |
|---|---|---|---|---|---|
| BC | retrain | **+0.15** (-0.18 to +0.09) | +0.14 (-0.17 to +0.18) | **+0.15** (-0.21 to +0.01) | +0.01 (-0.24 to +0.21) |
| BC | fine-tune last layer | -0.22 (-1.84 to +0.34) | -0.26 (-1.36 to +0.30) | -0.30 (-0.29 to +0.57) | -0.10 (-0.35 to +0.38) |
| BC | shift clock input 1 h | -0.26, range [-0.66, +0.22] | -0.15, range [-0.55, +0.23] | -0.15, range [-0.43, +0.13] | -0.68, range [-0.87, -0.50] |
| BC | reweight recent days | +0.06 (-0.30 to +0.23) | **+0.24** (-0.57 to +0.12) | +0.05 (-0.23 to +0.20) | -0.16 (-0.61 to +0.61) |
| Alberta | retrain | -0.01 (-0.04 to +0.06) | +0.03 (-0.06 to +0.06) | -0.05 (-0.06 to +0.06) | +0.01 (-0.01 to +0.08) |
| Alberta | fine-tune last layer | -0.12 (-0.85 to +0.09) | -0.07 (-0.62 to +0.27) | -0.11 (-0.17 to +0.06) | -0.07 (-0.16 to +0.09) |
| Alberta | shift clock input 1 h | -0.37, range [-0.44, -0.31] | -0.47, range [-0.57, -0.38] | -0.51, range [-0.58, -0.43] | -0.47, range [-0.52, -0.42] |
| Alberta | reweight recent days | -0.02 (-0.06 to +0.07) | -0.05 (-0.02 to +0.05) | -0.02 (-0.12 to +0.13) | +0.06 (-0.04 to +0.16) |
| Ontario without NW | retrain | +0.06 (-0.13 to +0.25) | +0.03 (-0.25 to +0.18) | -0.16 (-0.23 to +0.31) | +0.00 (-0.14 to +0.22) |
| Ontario without NW | fine-tune last layer | +0.27 (-1.12 to +0.40) | +0.04 (-0.86 to +0.14) | +0.02 (-1.17 to +0.14) | **+0.21** (-0.49 to +0.17) |
| Ontario without NW | shift clock input 1 h | +0.00, range [+0.00, +0.00] | +0.00, range [+0.00, +0.00] | +0.00, range [+0.00, +0.00] | +0.00, range [+0.00, +0.00] |
| Ontario without NW | reweight recent days | +0.05 (-0.19 to +0.21) | -0.10 (-0.23 to +0.02) | -0.23 (-0.66 to +0.30) | +0.33 (-0.07 to +0.37) |

In BC and Alberta 4 of 56 cells are above all ten ordinary winters. Chance alone would give about 5, though neighbouring cells aren't independent.

Shifting the clock input does nothing in an ordinary winter, or in Ontario, so it has a range instead. Fourteen days are only two blocks, so that range is very rough.

### Percent of lost accuracy recovered

Not given: neither region was worse than in every ordinary November.

## MLflow runs

| Model | Inputs | Seed | Run |
|---|---|---|---|
| same-hour-yesterday | past demand only | 0 | `ba99ad3d00d6488ca60fd21fa2a2774f` |
| same-hour-last-week | past demand only | 0 | `bc676869495d4c66b4e90f04f15349cb` |
| lightgbm | clock | 0 | `951a8b99ae4245ddbc9f0873659d5f99` |
| lightgbm | clock | 1 | `db35afa9553941e0afb744209b6a30c6` |
| lightgbm | clock | 2 | `3477a81f73324dce84bfa3007d6f4cf1` |
| lightgbm | clock + sun + UTC | 0 | `1a71da46a6f94c24b14df533d8684ee7` |
| lightgbm | clock + sun + UTC | 1 | `b2e68e406c074dcab36d35321b542916` |
| lightgbm | clock + sun + UTC | 2 | `e4c17e21d42040e1a185a92eba41c868` |
| transformer | clock | 0 | `cb5525548c4f47beac610a0dc16c7f0b` |
| transformer | clock | 1 | `249c2180a8ac41eb8ed4c4b50142329d` |
| transformer | clock | 2 | `73219e5f09784c9dbb2e82027d65275b` |
| transformer | clock + sun + UTC | 0 | `55a28a6d07e145a78a31659c239514f9` |
| transformer | clock + sun + UTC | 1 | `9651487a568740c19356795f5fe9c508` |
| transformer | clock + sun + UTC | 2 | `8f8e9f8adb024469903c60b68e0982c5` |
| scratch-net | clock | 0 | `05e2d772ea714c918931d275ea3a8477` |
| scratch-net | clock | 1 | `4453c49cf0ca42b4b725ca7da67bc0fc` |
| scratch-net | clock | 2 | `1fc18501d0b24ea892aee43bef710c63` |
| scratch-net | clock + sun + UTC | 0 | `190ff2e21c9d40489ca6ba38d1de08b7` |
| scratch-net | clock + sun + UTC | 1 | `95889e6ec684434386cb2906dec68716` |
| scratch-net | clock + sun + UTC | 2 | `3a189b5d32854e158d2f3ff840458014` |
| chronos-3-mini | clock | 0 | `52f3ae4ae8dd4c63b94fb9b46efef632` |
| chronos-3-mini | clock + sun + UTC | 0 | `9afb4b96de8e4b03b0498332430296a8` |
| chronos-3-mini-history-only | past demand only | 0 | `ffb161e64f204c4288bb4f264bcbfdd3` |
