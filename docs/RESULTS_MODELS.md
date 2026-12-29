# Trained and pretrained models: results

Written by `python -m baselines.report`. Don't edit by hand.

```
# without a GPU: uv sync --locked --group baselines
uv sync --locked --no-group cpu --extra cuda --group baselines
# then, with CLOCKBREAK_STAGED_DIR set, for each model:
uv run --no-sync python -m baselines.run_models grid --model lightgbm      # and transformer, scratch-net
uv run --no-sync python -m baselines.run_models final --model lightgbm     # and every other model:
# same-hour-yesterday, same-hour-last-week, transformer, scratch-net, chronos-3-mini, chronos-3-mini-history-only
uv run --no-sync python -m baselines.report
```

Machine: Windows 11, AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD, NVIDIA GeForce RTX 3060. lightgbm 4.7.0, torch 2.16.0+cpu, chronos-forecasting 3.0.0. 
Runs: 2026-12-26 to 2026-12-29 UTC, from commits 016237d, 0522c40, 0b8f1d0, 10854f9, 1e575ca, 2314c7e, 56c074f, 6ea4d99, 9a7ddf3, a3eadf7, a46257f, d78efb6, e459f0f, e605e1c, e705ccb, e763f1d, ea8ddde, ec0bf55. Real data, `data_version` 5eb222bd8b34, weather `none`. Every run used sealed data: demand from 1 November 2026 on was dropped on loading.

MAPE is in percent and lower is better. LightGBM and scratch-net (the temporal CNN in `src/model`) have 3 seeds everywhere; the Transformer has 3 on the tune period and the two newest Novembers and one elsewhere. Scores are means over seeds, with the lowest and highest seed in brackets. Square brackets are 95% block-bootstrap ranges (7-day blocks), which cover the choice of days, not of seeds. Regions have different data delays, so don't compare error levels between them.

## January to October 2026 (the tune period)

Trained through 2025. LightGBM, Transformer and scratch-net settings were picked on these same days, so their scores here are flattering.

| Model | Inputs | BC | Alberta | Ontario without NW |
|---|---|---|---|---|
| same-hour-yesterday | past demand only | 5.25 | 2.34 | 7.34 |
| same-hour-last-week | past demand only | 4.77 | 3.15 | 7.06 |
| lightgbm | clock | 3.34 (3.33 to 3.35) | 1.66 (1.65 to 1.67) | 5.31 (5.29 to 5.33) |
| lightgbm | clock + sun + UTC | 3.33 (3.33 to 3.34) | 1.66 (1.65 to 1.66) | 5.28 (5.26 to 5.31) |
| transformer | clock | 3.11 (3.08 to 3.14) | 1.52 (1.50 to 1.54) | 4.84 (4.79 to 4.87) |
| transformer | clock + sun + UTC | 3.11 (3.10 to 3.12) | 1.51 (1.49 to 1.52) | 4.79 (4.75 to 4.82) |
| scratch-net | clock | 3.22 (3.17 to 3.26) | 1.52 (1.50 to 1.52) | 4.71 (4.69 to 4.73) |
| scratch-net | clock + sun + UTC | 3.19 (3.16 to 3.22) | 1.51 (1.49 to 1.52) | 4.73 (4.69 to 4.78) |
| chronos-3-mini | clock | 3.84 | 1.68 | 5.08 |
| chronos-3-mini | clock + sun + UTC | 3.84 | 1.69 | 5.08 |
| chronos-3-mini-history-only | past demand only | 3.76 | 1.72 | 5.10 |

Difference from each simple baseline, in MAPE points. Below zero: the model has the smaller error.

| Model | Inputs | Against | BC | Alberta | Ontario without NW |
|---|---|---|---|---|---|
| lightgbm | clock | same-hour-yesterday | -1.91 [-2.34, -1.49] | -0.69 [-0.80, -0.57] | -2.03 [-2.55, -1.47] |
| lightgbm | clock | same-hour-last-week | -1.43 [-1.99, -0.93] | -1.50 [-1.77, -1.22] | -1.75 [-2.33, -1.20] |
| lightgbm | clock + sun + UTC | same-hour-yesterday | -1.92 [-2.35, -1.50] | -0.68 [-0.80, -0.57] | -2.05 [-2.58, -1.51] |
| lightgbm | clock + sun + UTC | same-hour-last-week | -1.43 [-1.99, -0.94] | -1.50 [-1.77, -1.22] | -1.78 [-2.35, -1.23] |
| transformer | clock | same-hour-yesterday | -2.14 [-2.59, -1.69] | -0.82 [-0.92, -0.73] | -2.50 [-3.02, -1.96] |
| transformer | clock | same-hour-last-week | -1.66 [-2.28, -1.11] | -1.64 [-1.92, -1.35] | -2.23 [-2.92, -1.61] |
| transformer | clock + sun + UTC | same-hour-yesterday | -2.14 [-2.59, -1.70] | -0.84 [-0.93, -0.74] | -2.55 [-3.05, -2.05] |
| transformer | clock + sun + UTC | same-hour-last-week | -1.66 [-2.30, -1.11] | -1.65 [-1.93, -1.37] | -2.28 [-3.00, -1.63] |
| scratch-net | clock | same-hour-yesterday | -2.03 [-2.46, -1.61] | -0.83 [-0.93, -0.72] | -2.63 [-3.10, -2.18] |
| scratch-net | clock | same-hour-last-week | -1.54 [-2.12, -1.03] | -1.64 [-1.92, -1.36] | -2.35 [-3.08, -1.67] |
| scratch-net | clock + sun + UTC | same-hour-yesterday | -2.06 [-2.48, -1.64] | -0.83 [-0.94, -0.73] | -2.60 [-3.07, -2.16] |
| scratch-net | clock + sun + UTC | same-hour-last-week | -1.57 [-2.14, -1.06] | -1.64 [-1.93, -1.37] | -2.33 [-3.07, -1.64] |
| chronos-3-mini | clock | same-hour-yesterday | -1.41 [-1.87, -0.97] | -0.66 [-0.76, -0.56] | -2.25 [-2.66, -1.85] |
| chronos-3-mini | clock | same-hour-last-week | -0.93 [-1.40, -0.52] | -1.47 [-1.78, -1.17] | -1.98 [-2.70, -1.40] |
| chronos-3-mini | clock + sun + UTC | same-hour-yesterday | -1.41 [-1.87, -0.98] | -0.66 [-0.76, -0.55] | -2.26 [-2.65, -1.87] |
| chronos-3-mini | clock + sun + UTC | same-hour-last-week | -0.93 [-1.41, -0.52] | -1.47 [-1.78, -1.16] | -1.98 [-2.71, -1.39] |
| chronos-3-mini-history-only | past demand only | same-hour-yesterday | -1.49 [-1.91, -1.08] | -0.62 [-0.71, -0.53] | -2.24 [-2.56, -1.91] |
| chronos-3-mini-history-only | past demand only | same-hour-last-week | -1.01 [-1.50, -0.56] | -1.44 [-1.74, -1.13] | -1.97 [-2.71, -1.34] |

## Past Novembers

28 days each side of the clock change. Each year's model was retrained on 2007 to the year before, with January to early October of that year used only to decide when to stop training. The settings themselves come from 2026, so these are not a fully blind test. Every region changed its clocks in all these years.

### BC

| Model | Inputs | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| same-hour-yesterday | past demand only | 4.49 | 5.58 | 4.58 | 5.58 | 4.73 | 5.56 | 6.01 | 4.81 | 4.70 | 4.82 | 5.09 |
| same-hour-last-week | past demand only | 3.66 | 6.02 | 3.71 | 4.72 | 5.34 | 4.69 | 6.63 | 5.39 | 3.68 | 4.62 | 4.85 |
| lightgbm | clock | 2.67 | 4.12 | 2.95 | 3.44 | 3.67 | 3.99 | 4.33 | 3.19 | 2.68 | 3.44 | 3.45 |
| lightgbm | clock + sun + UTC | 2.63 | 4.11 | 2.91 | 3.43 | 3.64 | 4.01 | 4.30 | 3.20 | 2.66 | 3.48 | 3.44 |
| transformer | clock | 2.61 | 4.06 | 3.06 | 3.45 | 3.58 | 3.96 | 4.26 | 3.26 | 2.60 | 3.36 | 3.42 |
| transformer | clock + sun + UTC | 2.54 | 3.87 | 2.99 | 3.49 | 3.40 | 3.96 | 4.23 | 3.15 | 2.55 | 3.42 | 3.36 |
| scratch-net | clock | 2.54 | 3.86 | 2.89 | 3.36 | 3.56 | 3.89 | 4.15 | 3.04 | 2.62 | 3.31 | 3.32 |
| scratch-net | clock + sun + UTC | 2.54 | 3.78 | 2.95 | 3.39 | 3.55 | 3.87 | 4.08 | 2.98 | 2.61 | 3.31 | 3.31 |
| chronos-3-mini | clock | 3.10 | 4.36 | 3.42 | 3.74 | 3.91 | 4.49 | 4.79 | 3.81 | 2.90 | 4.09 | 3.86 |
| chronos-3-mini | clock + sun + UTC | 3.10 | 4.37 | 3.35 | 3.74 | 3.94 | 4.46 | 4.74 | 3.81 | 2.92 | 4.09 | 3.85 |
| chronos-3-mini-history-only | past demand only | 3.16 | 4.33 | 3.25 | 3.82 | 4.16 | 4.53 | 5.11 | 4.04 | 3.00 | 4.04 | 3.94 |

### Alberta

| Model | Inputs | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| same-hour-yesterday | past demand only | 2.05 | 2.11 | 1.65 | 2.11 | 1.76 | 1.80 | 1.91 | 1.72 | 1.67 | 1.80 | 1.86 |
| same-hour-last-week | past demand only | 2.13 | 3.05 | 1.81 | 2.46 | 2.65 | 1.96 | 2.95 | 1.92 | 2.43 | 1.97 | 2.33 |
| lightgbm | clock | 1.05 | 1.58 | 1.25 | 1.41 | 1.51 | 1.35 | 1.38 | 1.21 | 1.14 | 1.16 | 1.30 |
| lightgbm | clock + sun + UTC | 1.03 | 1.59 | 1.26 | 1.38 | 1.52 | 1.34 | 1.40 | 1.19 | 1.15 | 1.18 | 1.31 |
| transformer | clock | 1.22 | 1.54 | 1.30 | 1.32 | 1.39 | 1.32 | 1.27 | 1.24 | 1.07 | 1.19 | 1.29 |
| transformer | clock + sun + UTC | 1.15 | 1.45 | 1.31 | 1.23 | 1.40 | 1.27 | 1.29 | 1.20 | 1.07 | 1.21 | 1.26 |
| scratch-net | clock | 1.13 | 1.36 | 1.17 | 1.22 | 1.41 | 1.36 | 1.31 | 1.29 | 1.08 | 1.12 | 1.25 |
| scratch-net | clock + sun + UTC | 1.09 | 1.38 | 1.16 | 1.22 | 1.40 | 1.35 | 1.29 | 1.27 | 1.05 | 1.10 | 1.23 |
| chronos-3-mini | clock | 1.39 | 1.54 | 1.14 | 1.57 | 1.45 | 1.34 | 1.40 | 1.29 | 1.26 | 1.35 | 1.37 |
| chronos-3-mini | clock + sun + UTC | 1.40 | 1.55 | 1.15 | 1.58 | 1.47 | 1.35 | 1.41 | 1.30 | 1.28 | 1.36 | 1.39 |
| chronos-3-mini-history-only | past demand only | 1.42 | 1.53 | 1.19 | 1.56 | 1.47 | 1.40 | 1.42 | 1.36 | 1.29 | 1.38 | 1.40 |

### Ontario without NW

| Model | Inputs | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| same-hour-yesterday | past demand only | 7.44 | 6.14 | 7.24 | 6.43 | 7.14 | 6.12 | 7.01 | 6.31 | 5.36 | 5.50 | 6.47 |
| same-hour-last-week | past demand only | 4.86 | 4.11 | 4.45 | 5.36 | 5.87 | 4.51 | 5.84 | 5.35 | 4.03 | 4.80 | 4.92 |
| lightgbm | clock | 3.00 | 3.31 | 3.43 | 3.45 | 4.19 | 3.34 | 3.50 | 3.43 | 3.02 | 3.58 | 3.42 |
| lightgbm | clock + sun + UTC | 2.94 | 3.29 | 3.42 | 3.43 | 4.16 | 3.30 | 3.50 | 3.42 | 3.01 | 3.60 | 3.41 |
| transformer | clock | 3.01 | 3.26 | 3.34 | 3.13 | 4.00 | 3.10 | 3.57 | 3.35 | 2.92 | 3.20 | 3.29 |
| transformer | clock + sun + UTC | 2.84 | 3.23 | 3.18 | 3.26 | 4.03 | 3.05 | 3.56 | 3.29 | 2.87 | 3.22 | 3.25 |
| scratch-net | clock | 2.98 | 3.31 | 3.23 | 3.44 | 4.03 | 3.21 | 3.66 | 3.29 | 2.85 | 3.16 | 3.31 |
| scratch-net | clock + sun + UTC | 2.96 | 3.35 | 3.23 | 3.40 | 4.06 | 3.18 | 3.65 | 3.29 | 2.81 | 3.17 | 3.31 |
| chronos-3-mini | clock | 3.40 | 3.68 | 3.64 | 3.49 | 4.57 | 3.86 | 4.08 | 4.03 | 3.41 | 4.16 | 3.83 |
| chronos-3-mini | clock + sun + UTC | 3.40 | 3.65 | 3.68 | 3.49 | 4.60 | 3.87 | 4.13 | 4.01 | 3.41 | 4.12 | 3.84 |
| chronos-3-mini-history-only | past demand only | 3.57 | 3.55 | 3.91 | 3.47 | 4.61 | 3.78 | 4.09 | 3.90 | 3.32 | 3.98 | 3.82 |

### Losses to a simple baseline

Every region and period where a model's mean error was at or above that of either simple baseline.

0 of 594 comparisons.

## Clock only against clock + sun + UTC

Error with sun and UTC minus error with the clock only, in MAPE points. Below zero: the extra inputs went with a smaller error. `Seed gap` is the largest difference between two seeds of the same model on the tune period; a difference smaller than that is not a finding.

| Model | Region | Tune period | Seed gap | Novembers: mean (range) | Novembers with smaller error |
|---|---|---|---|---|---|
| lightgbm | BC | -0.00 [-0.03, +0.02] | 0.02 | -0.01 (-0.04 to +0.03) | 7 of 10 |
| lightgbm | Alberta | +0.00 [-0.01, +0.01] | 0.02 | +0.00 (-0.03 to +0.02) | 4 of 10 |
| lightgbm | Ontario without NW | -0.03 [-0.06, +0.01] | 0.04 | -0.02 (-0.06 to +0.02) | 9 of 10 |
| transformer | BC | -0.00 [-0.04, +0.04] | 0.06 | -0.06 (-0.19 to +0.06) | 7 of 10 |
| transformer | Alberta | -0.01 [-0.04, +0.01] | 0.03 | -0.03 (-0.09 to +0.03) | 5 of 10 |
| transformer | Ontario without NW | -0.05 [-0.15, +0.04] | 0.08 | -0.04 (-0.17 to +0.13) | 7 of 10 |
| scratch-net | BC | -0.03 [-0.07, +0.01] | 0.09 | -0.02 (-0.07 to +0.06) | 7 of 10 |
| scratch-net | Alberta | -0.00 [-0.02, +0.01] | 0.03 | -0.01 (-0.04 to +0.02) | 9 of 10 |
| scratch-net | Ontario without NW | +0.02 [-0.02, +0.06] | 0.09 | -0.01 (-0.04 to +0.04) | 6 of 10 |
| chronos-3-mini | BC | +0.00 [-0.03, +0.03] | no training | -0.01 (-0.07 to +0.03) | 6 of 10 |
| chronos-3-mini | Alberta | +0.01 [-0.00, +0.02] | no training | +0.01 (+0.00 to +0.02) | 0 of 10 |
| chronos-3-mini | Ontario without NW | -0.00 [-0.03, +0.03] | no training | +0.01 (-0.04 to +0.05) | 4 of 10 |

## Error change around the clock change, in normal years

`jump_minus_ontario`: how much more a region's MAPE rose after the change than Ontario's did, in points. Nothing unusual happened to the clocks in these years, so this is the spread that November 2026 has to be compared with. Lowest, mean and highest November.

| Model | Inputs | BC | Alberta |
|---|---|---|---|
| same-hour-yesterday | past demand only | -2.41 / +0.69 / +2.92 | -1.18 / +1.02 / +2.60 |
| same-hour-last-week | past demand only | -2.32 / +0.30 / +2.51 | -1.95 / -0.04 / +1.48 |
| lightgbm | clock | -2.23 / -0.15 / +1.52 | -1.31 / -0.24 / +0.83 |
| lightgbm | clock + sun + UTC | -2.34 / -0.18 / +1.44 | -1.35 / -0.23 / +0.83 |
| transformer | clock | -1.72 / -0.13 / +1.47 | -0.81 / -0.12 / +0.87 |
| transformer | clock + sun + UTC | -1.79 / -0.12 / +1.48 | -0.98 / -0.15 / +0.73 |
| scratch-net | clock | -2.21 / -0.24 / +1.32 | -1.13 / -0.22 / +0.58 |
| scratch-net | clock + sun + UTC | -2.11 / -0.24 / +1.18 | -1.13 / -0.20 / +0.70 |
| chronos-3-mini | clock | -2.27 / +0.49 / +2.41 | -0.98 / +0.27 / +1.15 |
| chronos-3-mini | clock + sun + UTC | -2.30 / +0.47 / +2.36 | -0.91 / +0.27 / +1.06 |
| chronos-3-mini-history-only | past demand only | -2.50 / +0.22 / +2.10 | -1.03 / +0.17 / +0.98 |

## How settings were chosen

Tune period, seed 0, mean MAPE over the three regions. The cheapest setting within 0.01 points of the best mean is used everywhere, for both input sets; that tolerance was set after seeing LightGBM's rows, which barely differ. The first grid runs started before their code was committed. The Transformer's grid ran on PyTorch's slower attention code; later fits use the faster one, which rounds differently. Its seed 0 scores on the tune period reuse the grid's fit. scratch-net's grid was committed before any of its runs. Its layers and loss were picked before that, by training through 2024 and comparing errors on all of 2025, so its November 2025 score isn't fully blind either.

| Model | Settings | clock | clock + sun + UTC | Mean | Used |
|---|---|---|---|---|---|
| lightgbm | `{"chunk": 200, "learning_rate": 0.025, "max_chunks": 15, "min_data_in_leaf": 100, "num_leaves": 63}` | 3.424 | 3.421 | 3.422 |  |
| lightgbm | `{"chunk": 200, "learning_rate": 0.05, "max_chunks": 15, "min_data_in_leaf": 100, "num_leaves": 31}` | 3.428 | 3.421 | 3.424 | yes |
| lightgbm | `{"chunk": 200, "learning_rate": 0.05, "max_chunks": 15, "min_data_in_leaf": 100, "num_leaves": 63}` | 3.429 | 3.424 | 3.426 |  |
| lightgbm | `{"chunk": 200, "learning_rate": 0.05, "max_chunks": 15, "min_data_in_leaf": 100, "num_leaves": 127}` | 3.431 | 3.423 | 3.427 |  |
| lightgbm | `{"chunk": 200, "learning_rate": 0.05, "max_chunks": 15, "min_data_in_leaf": 400, "num_leaves": 63}` | 3.434 | 3.424 | 3.429 |  |
| scratch-net | `{"batch": 128, "dropout": 0.1, "epochs": 20, "hidden": 64, "lr": 0.001}` | 3.142 | 3.125 | 3.134 | yes |
| scratch-net | `{"batch": 128, "dropout": 0.0, "epochs": 10, "hidden": 64, "lr": 0.001}` | 3.200 | 3.122 | 3.161 |  |
| scratch-net | `{"batch": 128, "dropout": 0.1, "epochs": 10, "hidden": 128, "lr": 0.001}` | 3.179 | 3.163 | 3.171 |  |
| scratch-net | `{"batch": 128, "dropout": 0.1, "epochs": 10, "hidden": 64, "lr": 0.003}` | 3.179 | 3.172 | 3.176 |  |
| scratch-net | `{"batch": 128, "dropout": 0.1, "epochs": 10, "hidden": 64, "lr": 0.001}` | 3.213 | 3.174 | 3.193 |  |
| scratch-net | `{"batch": 128, "dropout": 0.1, "epochs": 10, "hidden": 32, "lr": 0.001}` | 3.262 | 3.236 | 3.249 |  |
| transformer | `{"batch": 128, "dropout": 0.1, "epochs": 24, "layers": 3, "lr": 0.001, "width": 96}` | 3.148 | 3.126 | 3.137 | yes |
| transformer | `{"batch": 128, "dropout": 0.1, "epochs": 12, "layers": 3, "lr": 0.001, "width": 96}` | 3.226 | 3.152 | 3.189 |  |
| transformer | `{"batch": 128, "dropout": 0.0, "epochs": 12, "layers": 3, "lr": 0.001, "width": 96}` | 3.220 | 3.188 | 3.204 |  |
| transformer | `{"batch": 128, "dropout": 0.1, "epochs": 12, "layers": 2, "lr": 0.001, "width": 64}` | 3.287 | 3.236 | 3.261 |  |
| transformer | `{"batch": 128, "dropout": 0.1, "epochs": 12, "layers": 3, "lr": 0.0003, "width": 96}` | 3.711 | 3.378 | 3.545 |  |

## Limits

- Chronos-3-mini is `amazon/chronos-3-mini`, Apache-2.0, at a pinned revision, with no training here. Its card gives a training cutoff of 15 January 2025, and its data list includes electricity series. Whether it saw this demand isn't stated, so Novembers before 2025 aren't a clean test for it.
- Its sun and clock inputs are missing for the hours between the last published demand and midnight, because the shared windows don't offer them. That may hold those two rows back.
- All models see 14 days of demand history at most. No weather is used.
- History holds final figures, not the first versions a live forecast would get.
- November 2026 is left out of this page. It is judged by its own rules in [RESULTS_2026.md](RESULTS_2026.md).

## MLflow runs

Seeds in order 0, 1, 2. Runs are stored locally and aren't in git.

| Model | Inputs | Period | Runs |
|---|---|---|---|
| same-hour-yesterday | past demand only | tune | adb61ea2148f427f8193321b8cacdaa3 |
| same-hour-yesterday | past demand only | nov-2016 | 8c96455c12d7463293c4a8a373fc26cd |
| same-hour-yesterday | past demand only | nov-2017 | 5bfe59fbaa9f44a59dc7e00e4f1ad9fd |
| same-hour-yesterday | past demand only | nov-2018 | b3d6eea0d462440c839a622254832938 |
| same-hour-yesterday | past demand only | nov-2019 | 931ca06137a741b0a3d9ced60e1007de |
| same-hour-yesterday | past demand only | nov-2020 | 4bf1ceb7eaf1435e98dc84c81add0aee |
| same-hour-yesterday | past demand only | nov-2021 | a7cca9c3223c435d9f89bda92fa3430c |
| same-hour-yesterday | past demand only | nov-2022 | 19f64c74f8a7471182a5b2ce7982dd1d |
| same-hour-yesterday | past demand only | nov-2023 | bdcdd756e74b4015b01eed751f5ba35b |
| same-hour-yesterday | past demand only | nov-2024 | 6a274ba0abc74540be72f89abe4d93ca |
| same-hour-yesterday | past demand only | nov-2025 | 915c4cd28ebb49cbbbba05f9e9620f03 |
| same-hour-last-week | past demand only | tune | 0cedfc74e6e44dc3a0327583ed77b142 |
| same-hour-last-week | past demand only | nov-2016 | 682a3431cb1d42a5bd83bdd5f001ce81 |
| same-hour-last-week | past demand only | nov-2017 | f1a07a62d90e42cb924eea7e861cce8a |
| same-hour-last-week | past demand only | nov-2018 | c34853a4d3f74829a20b000ef5d34c9b |
| same-hour-last-week | past demand only | nov-2019 | 198222bade804c87b7323001c6973221 |
| same-hour-last-week | past demand only | nov-2020 | 53a2c7cea3c746a79c2e5c44e74a3b21 |
| same-hour-last-week | past demand only | nov-2021 | e30044cf96564a9ea6b7064e7be2ce1a |
| same-hour-last-week | past demand only | nov-2022 | 6e976e5af58f474e8d56c352edc5c447 |
| same-hour-last-week | past demand only | nov-2023 | 4e55957e10da4ca2afd0a3bcdb1374fc |
| same-hour-last-week | past demand only | nov-2024 | ac63206ebd6240a085377b5bd6bd1629 |
| same-hour-last-week | past demand only | nov-2025 | d08c18fe482c41ff87dad45c9891c24f |
| lightgbm | clock | tune | 453f1fd9f53644c3bcb2e75e80a5b5d8 6b766853e12d47cfb32b07769e60715f 0a554fee5e3a45f4b57814254dfd1a40 |
| lightgbm | clock | nov-2016 | 222561a00cfd4eee81dc34a78a479ac4 08ab2dc1855c4ff18c98436eb968b057 b8ed3bbfcf5e4fb1a53be3eef0c789f2 |
| lightgbm | clock | nov-2017 | 484a6a2d5c6b4b849711153d0aa233bc ab46e9347c224c3d954c703f7dd5a920 27584f811f48462295d4f46cbf82de34 |
| lightgbm | clock | nov-2018 | 3d9f588bd5c34ac2858b42d35b45dc06 b6946ec44429466686f0707bb9195597 0c57a439c8264d449362e8e799bd007d |
| lightgbm | clock | nov-2019 | b18e72bf7e2c443f9c1f41025820bdeb 58a2a7f737f5422c8135e7f304c8bbb2 a54cea6aa1384020b17eb7de27d3d0ca |
| lightgbm | clock | nov-2020 | 8b626bddf6594bdf83cc54f71f42ff13 63a3d38fbaea430e8ca9e797c628ff0b 8ff94a50c6a247af84528337ea312c6a |
| lightgbm | clock | nov-2021 | 6c24c32860bb43d88f1d1e3f585558ae 12166dc335bb42f5a6894005a0ba5ea0 519a278d198848edbf8d621b2536cf50 |
| lightgbm | clock | nov-2022 | f0fc56d69f31473d829b2ae4f59bc823 2ba2c0069599455689fb028b4b7587a0 695d0fd13b71428ebeedc1a04f4ef75b |
| lightgbm | clock | nov-2023 | d71d16d83d0e44ca8226be9a67f21275 dda4e4598ebc4c7389d7f662dcb17baf 82e5670da00741dc83574198c4651d67 |
| lightgbm | clock | nov-2024 | 25f44b05ae0747f89ee739d5e65123a2 ddcc5f75fc9c4479a669bdccaba7cecf bda3fa48b5fe42c7a5fe2a45968d6e75 |
| lightgbm | clock | nov-2025 | 086b727248924a3398233b8c2f86a790 7a7a47835081415ca8768fa440e84f52 51ea8713be0044318f4b9fa17ed9f541 |
| lightgbm | clock + sun + UTC | tune | 3b09977b2c7b4995afbe6a00aef7bc3d 8519d3330d8841c0b2b327070ae5d9e9 75cecb593d18465993f6f8715ac378aa |
| lightgbm | clock + sun + UTC | nov-2016 | 8cd068598bfc45df8c5438b62cd408e6 46a5896de9a040359c21a6f898bc2cec 2543c549394c40f08c807f8f62b7b110 |
| lightgbm | clock + sun + UTC | nov-2017 | ad6f9230c71b48e98f4d28a2df8bb860 51f5cf82a3c24bf585a24520adbf3af9 5a4deb285d8b4d6a96355970d36f2b29 |
| lightgbm | clock + sun + UTC | nov-2018 | 4e148885adb34502903d56725e6539c9 a608b032f470497a89c58ef615556d25 210e6559dceb4ba1a1df581cc42d525d |
| lightgbm | clock + sun + UTC | nov-2019 | 3bbf46b3c3184001abc782d63ee2149a 91e178cfa2e044af8d4c4b41ba253e94 0f301998e2d841f9a385de76718683b0 |
| lightgbm | clock + sun + UTC | nov-2020 | f328749d975d4159833a75798b10be8a fd8aee7e1cd04f50b492f35bb552b188 8b02010f5bfe4e749df7c3b985766fd5 |
| lightgbm | clock + sun + UTC | nov-2021 | fa61f5e55e924604a1b07d55d039f491 4dff9a88b1ef44d3bdd02f4da9fe0ed8 079532457001471a9023b3dc48a19d63 |
| lightgbm | clock + sun + UTC | nov-2022 | 1c07fba902f2428085e5acb304dd276a 64261893f20c4ba9b1eb3346e47c20ee bca631bcc14f489c80804ed8f7bedf1c |
| lightgbm | clock + sun + UTC | nov-2023 | 3da7a8d40cc44f3c82e6accbaee2c577 dd3f354752c44b58957e5157dd0e3527 3031b541e4c44e0c933b84f92e8456ee |
| lightgbm | clock + sun + UTC | nov-2024 | b19ecf423dd24b33b1fa0ebb128df7c6 7a114c21b3a44b538eb5292a922a2025 c95b30f4845b4865be61c441e5dc4cf0 |
| lightgbm | clock + sun + UTC | nov-2025 | ec3a79e8940a491789096c60e6ac59e2 e555ae9d3dae4db1939c49a7d015088f 45daf0f17d4e4110aa94e84ab5e3518e |
| transformer | clock | tune | 374d998b6c914571ae110c5155632550 600e756c6e6a466f8e5b7cac2e92f961 af4cb49e8efc4ab58e96b5233b28e065 |
| transformer | clock | nov-2016 | df2175dc3f824e349d8867d7fe6cccdb |
| transformer | clock | nov-2017 | 79d7e3d108d949e6b216f2ba0dc9df5a |
| transformer | clock | nov-2018 | 929b149644844ae8afc29e0694516898 |
| transformer | clock | nov-2019 | b05d77eea30c4087a079ef05651602e0 |
| transformer | clock | nov-2020 | e29c0b393ea6470d80bd94cd486bdfe6 |
| transformer | clock | nov-2021 | d5d4c6eb8fb742f99524b2328241f942 |
| transformer | clock | nov-2022 | c684eae8194141f49d65acd412e4e3e0 |
| transformer | clock | nov-2023 | 63687fc2a0db47a88fef4d233a529322 |
| transformer | clock | nov-2024 | cb2a19503015485fbabc01904d213292 ce07d61fa35a4b4b92a263c204a2a672 19736a886b554eb89337bde0a8570592 |
| transformer | clock | nov-2025 | 901b7d91c45741969307b67cfabdc07c efada75ffd1c49088797cc0235416d77 6eabdc9bf70d4bd4b06187f36e5a1bac |
| transformer | clock + sun + UTC | tune | 7475dac7572d48e1911e75fd0130f1d2 9dd072bcef5e4c9d8ffe863af0ef0466 15ba75de2eaf4f42a92cf3d613a4da51 |
| transformer | clock + sun + UTC | nov-2016 | e4e0f0b568b448c3be7871ab5612e40e |
| transformer | clock + sun + UTC | nov-2017 | 84c0b776059a4520be4d09f277de9c75 |
| transformer | clock + sun + UTC | nov-2018 | 92fe2a85519940daabb9bb9484a6f849 |
| transformer | clock + sun + UTC | nov-2019 | dd0c56cdff14445187382976480553b4 |
| transformer | clock + sun + UTC | nov-2020 | 792b9cc2544c411cad4561e6b447150c |
| transformer | clock + sun + UTC | nov-2021 | a8558747ea6440f3a9675a761295e7cf |
| transformer | clock + sun + UTC | nov-2022 | c9abd4dada20477887ae4a73f96b44a7 |
| transformer | clock + sun + UTC | nov-2023 | de2043143a274af882ccf78641e36247 |
| transformer | clock + sun + UTC | nov-2024 | a40d1d180bc44f84b2e0e73cab608af6 c5ea9f0502a34db593ba5da9b1ff33e8 a8eca47da58c4da697e4d8b4f06f9e8a |
| transformer | clock + sun + UTC | nov-2025 | ec03dcc8a0564c0e9bd4db901be9b2c0 29f2fd8fbd3d49298bffb447f6d32b2d 95e3934ea1a04aaa9f5f9015e0aa133c |
| scratch-net | clock | tune | 8f54091b6cc44bdb82c596cb6f87f9bb 544e98fe8bc74216a5ce6c09e7ed2622 e5c57a22908046359e1a99daf8f574ae |
| scratch-net | clock | nov-2016 | 7b940691e57c4d6ab4927edd4a969d9c f445f3173cbf42feb930fcb212f728d5 487791b1b28849e6bcc5be2808920a42 |
| scratch-net | clock | nov-2017 | 77768b8c69b54a518c2b172b2e1d4847 74302309d8ec4c298b3d36f893e8db98 a85d8d618a1c46cfae66cb2a01ba4c74 |
| scratch-net | clock | nov-2018 | a6965ffd25a54a6098734785baaeb967 d8893d23886a420685205ea7b963c1af 5072e1daeea74a8b8ba1eb5414d27fc3 |
| scratch-net | clock | nov-2019 | 99686f5afa254b0eb32d80187dad7bf1 7fb16b1835cb47c889e9474c40ca5d8c 9f9762c27b124557b3d10681d42c8875 |
| scratch-net | clock | nov-2020 | fb54f0cef14945bcab891dc5c98a843b d74fb05e320a44469c335262b728a68b ee979cc42a59423baea93107e05f4263 |
| scratch-net | clock | nov-2021 | 8d2e7de43dc342838013a3f970a35633 15b191443d6f489c8efe8d989b13a193 bc91faa1e276448caa21cb71fdde9a17 |
| scratch-net | clock | nov-2022 | 90b42ad43411476c9c0c91b5ac5521f9 af8bae782b1e486d83ef1cb6bfe0e990 57d303264e7e44a985b22444be7421c2 |
| scratch-net | clock | nov-2023 | a3fa019665744c2898c6c463e4e9efb2 1b5f5e297f974ad9b77a1fccf0ad8540 0905c98b160c44cc8c7997672c56b8c8 |
| scratch-net | clock | nov-2024 | 837789e88e2d48d28e6dee1fa7351572 fe2a0e9f1b1044f898e6709e820b3011 dfa27bc7784f4582981fbb3ac47d94d7 |
| scratch-net | clock | nov-2025 | a4bb1508d94540bf998394aa7618f63d b8914e0093614181be60e9beacfefc79 0cd51762271c49e4a0fa57f442d05800 |
| scratch-net | clock + sun + UTC | tune | ea18d610ceb94319a7e8ae58f94acdcd 656c13583a2b485696a60281a97eaa6b b689e324c40040cfa92776f703c3aebe |
| scratch-net | clock + sun + UTC | nov-2016 | bc7bacaca9324a57a7c05189830726f9 5e4129f8d6684cc9a6b98252624ffc33 86d66e5b9192490e8a3ea431002919d0 |
| scratch-net | clock + sun + UTC | nov-2017 | 951b37c9d308476b9364360bf1cab208 c97d3307930d4d99ab517e781555e59a 47b9f924b2a24c8ba9702bcff240d858 |
| scratch-net | clock + sun + UTC | nov-2018 | 65cea1dd18ad4187879c8f4a26c669ae 8746da955291444a91fdd557f1d6940c ca8c801960814382994309dbeb885d16 |
| scratch-net | clock + sun + UTC | nov-2019 | f588a7f8a99644c58e49661ba84eb940 90c44d6ed3a8430880635208d64cc455 6f93c3b750a34d0c844bec26e8946fe1 |
| scratch-net | clock + sun + UTC | nov-2020 | fe7cc6445cd84e9fba49a320a83c5e28 a9632a9ac57f494abbc145c12a085985 0cade00724db42a1b04ad28428a3188a |
| scratch-net | clock + sun + UTC | nov-2021 | 1b2535f816624a869e8cc2a344f45285 742be32a310d412a8bebb56f271120aa 0990449ed6f644fb9f999de8aaf3bcbd |
| scratch-net | clock + sun + UTC | nov-2022 | 9e9e76587d084f798e782a8e50f9499d d00c8d42510142b6ac099b309ad00f93 98687ab0445b439cadc74da9a025caac |
| scratch-net | clock + sun + UTC | nov-2023 | 73c95657b045483e90e73fce5b9a12e0 faeed69abebb4fcead1078f34c01cd1e 432b1d1b043045659cdec95c7f244ff9 |
| scratch-net | clock + sun + UTC | nov-2024 | 0bbbd83c161c41d7bbfc02c8dbcc42cd 525039d66179400a8a1e71e10dda5a5d 7f4a8cf6ba444de988039de8d26bf924 |
| scratch-net | clock + sun + UTC | nov-2025 | f8e8dbda50ca47a6adefaf5ee4ccef38 c93b7ba22ea34be9b2fd83962462c50a 9194fd08babb42c7b915f90ac2c2a2c5 |
| chronos-3-mini | clock | tune | 98139a2092324e1bb71f1b8b3cd9e03b |
| chronos-3-mini | clock | nov-2016 | 55699e5062544f5d97fac4af3281b533 |
| chronos-3-mini | clock | nov-2017 | 4f2bcfb217f44567801fa78efb1b3f12 |
| chronos-3-mini | clock | nov-2018 | f2c61689cff14ef0bc77d061483a1d44 |
| chronos-3-mini | clock | nov-2019 | 54837d45aaa74ba8a454adb556fa1a52 |
| chronos-3-mini | clock | nov-2020 | 7f438eabd00f4d548e1c31407b7a4f16 |
| chronos-3-mini | clock | nov-2021 | fa7cd4e7f68446cb8269c6ca6df47b0b |
| chronos-3-mini | clock | nov-2022 | c6a72a55b9ca49f394a0796f02869738 |
| chronos-3-mini | clock | nov-2023 | 6bc54cb7e9df4fb5a1b1fcb2594fdac6 |
| chronos-3-mini | clock | nov-2024 | 54f52a84f7164ffdafabc55605c64afb |
| chronos-3-mini | clock | nov-2025 | 61a5395057a744d29abef01110fa420d |
| chronos-3-mini | clock + sun + UTC | tune | 45c5f8cb657649ea8571d6eaf1cba257 |
| chronos-3-mini | clock + sun + UTC | nov-2016 | b95914153f714e6b9e38a8691bae6fae |
| chronos-3-mini | clock + sun + UTC | nov-2017 | eef181655c16497f8d4047b3c04cc482 |
| chronos-3-mini | clock + sun + UTC | nov-2018 | 49641a638dfb4fbe82f96329648bbd82 |
| chronos-3-mini | clock + sun + UTC | nov-2019 | 96f7f430d9bc4c11b82ebd597b93053c |
| chronos-3-mini | clock + sun + UTC | nov-2020 | 763412e28a1b46a69df1c2006258eefc |
| chronos-3-mini | clock + sun + UTC | nov-2021 | b9805ccd60fe495fb85380820a314e73 |
| chronos-3-mini | clock + sun + UTC | nov-2022 | 015318e372124f6092599c5974dc2b62 |
| chronos-3-mini | clock + sun + UTC | nov-2023 | 701b95692aa34976a8769d25ee4fa32d |
| chronos-3-mini | clock + sun + UTC | nov-2024 | b34be7ebea2f428cb9d5c9b639d205df |
| chronos-3-mini | clock + sun + UTC | nov-2025 | 5cd086ee8fe742a890420d195d2c5cd6 |
| chronos-3-mini-history-only | past demand only | tune | b559318c3205482ea8edfa92055bd4eb |
| chronos-3-mini-history-only | past demand only | nov-2016 | e7f9fbf83e1b4f4db2c8dbb20aa4d0ad |
| chronos-3-mini-history-only | past demand only | nov-2017 | 5a0fa4b349a8476a98eab8789b8ec73a |
| chronos-3-mini-history-only | past demand only | nov-2018 | e2bedbf55d8f4236b168bc0673013a9a |
| chronos-3-mini-history-only | past demand only | nov-2019 | 05dc6a4d42ac4f5c81efe66f9f6f6a33 |
| chronos-3-mini-history-only | past demand only | nov-2020 | c21e007000cf4455af753613f44e735f |
| chronos-3-mini-history-only | past demand only | nov-2021 | 0f65d5f606b544ae9f8e4b2043bae1d7 |
| chronos-3-mini-history-only | past demand only | nov-2022 | 36f1eb76676e4067b60693fd47c81239 |
| chronos-3-mini-history-only | past demand only | nov-2023 | 6915e145b590413d884db06d9c493859 |
| chronos-3-mini-history-only | past demand only | nov-2024 | 6b2943d6cc034eecaf65c0a6779b1bb3 |
| chronos-3-mini-history-only | past demand only | nov-2025 | 83dc0e6472d44d72bf1ed68bd28e21e0 |
