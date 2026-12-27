# Results: repairs, simulated clock changes and the drift alarm

Written by `python -m adapt.report` on 2026-12-27. Windows 11, AMD Ryzen 7 5800X, CPU only, at most 4 threads. Data: staged, version `5eb222bd8b34`, sealed (nothing from 1 November 2026 on was read).

**Every clock change on this page marked SIMULATED never happened.** Real demand from past winters was altered to look as if BC and Alberta had skipped that year's fall-back. The method and what it cannot capture are at the top of `src/adapt/simulate.py`. These numbers say nothing yet about November 2026.

```
# Runs of 2026-12-26 use commit 016237d; the naive jump tables c8be991 (same jump code); clock_sun runs 2026-12-27, e763f1d
# CLOCKBREAK_STAGED_DIR=<last-clock-change>/data/staged, OMP_NUM_THREADS=4, uv sync --group baselines
S='{"learning_rate":0.1,"chunk":100,"max_chunks":4}'
G='--model baselines.gbm:LightGBMForecaster'
for f in clock clock_sun; do
  python -m adapt.experiment repair $G --feature-set $f --settings "$S" --train-years 5 --years 2016-2025
  python -m adapt.experiment drift $G --feature-set $f --settings "$S" --train-years 5 --years 2013-2025
done
python -m adapt.experiment repair --model adapt.reference:TinyNet --train-years 5 --years 2016-2025
python -m adapt.jump --model baselines.naive:SameHourYesterday --years 2010-2025 --csv data/adapt/jump-SameHourYesterday.csv
python -m adapt.jump --model baselines.naive:SameHourLastWeek --years 2010-2025 --csv data/adapt/jump-SameHourLastWeek.csv
for y in $(seq 2016 2025); do python -m adapt.jump $G --years $y --csv data/adapt/jump-lightgbm-$y.csv; done
python -m adapt.report --commands <this list>
```

Ranges are 95%. Pooled tables resample whole years, then 7-day blocks inside each year (2,000 draws).

## 1. Can the simulation tell habits from the sun?

Error of the fitted daily shape (percent) in the 28 days after a real clock change, which the fit never saw. If people follow the clock, using the real clock must beat pretending the clocks hadn't moved.

| Region | Real clock | Old clock | Years real clock won, 2011-2025 |
| --- | --- | --- | --- |
| AB | 1.03 | 1.85 | 15 of 15 |
| BC | 2.32 | 3.88 | 15 of 15 |
| ON_EX_NW | 2.44 | 4.04 | 15 of 15 |

**How big is the simulated change?** Mean percent difference between simulated and real demand in the 28 days after, 2016-2025. The second column is what is new to a model that is told the clock hour: only the sun, the temperature and leftover noise have moved against the clock.

| Region | Next to the same moment | Next to the same clock hour |
| --- | --- | --- |
| AB | 1.33 | 0.52 |
| BC | 2.76 | 0.87 |

## 2. SIMULATED: what an untouched model loses (lightgbm, clock inputs)

Extra MAPE in points against the same days of the real winter, by days since the change. 13 winters, 2013-2025.

| Days since change | BC | AB |
| --- | --- | --- |
| 1-3 | -0.20 [-0.37, -0.05] | -0.04 [-0.09, +0.02] |
| 4-7 | -0.06 [-0.10, -0.02] | +0.02 [-0.01, +0.05] |
| 8-14 | +0.04 [-0.01, +0.09] | -0.01 [-0.06, +0.03] |
| 15-28 | -0.05 [-0.09, -0.01] | -0.00 [-0.02, +0.01] |
| 29-45 | -0.03 [-0.09, +0.01] | +0.00 [-0.01, +0.02] |

## 2. SIMULATED: what an untouched model loses (lightgbm, clock_sun inputs)

Extra MAPE in points against the same days of the real winter, by days since the change. 13 winters, 2013-2025.

| Days since change | BC | AB |
| --- | --- | --- |
| 1-3 | -0.13 [-0.37, +0.03] | -0.06 [-0.12, -0.01] |
| 4-7 | -0.03 [-0.08, +0.04] | +0.01 [-0.02, +0.04] |
| 8-14 | +0.03 [-0.02, +0.09] | -0.01 [-0.04, +0.02] |
| 15-28 | -0.01 [-0.05, +0.03] | -0.00 [-0.03, +0.02] |
| 29-45 | -0.00 [-0.06, +0.05] | +0.01 [-0.01, +0.03] |

## 3. SIMULATED: days of new data versus error recovered (lightgbm, clock inputs)

10 winters, 2016-2025. Points of MAPE recovered: positive is better. The gain the same repair makes in the real winter, where nothing broke, is taken off.

**The 14 days after each repair could go into use** (columns cover different days):

| Region | Repair | 3 days | 7 days | 14 days | 28 days |
| --- | --- | --- | --- | --- | --- |
| BC | retrain | +0.01 [-0.09, +0.12] | -0.03 [-0.12, +0.06] | +0.05 [-0.04, +0.14] | -0.04 [-0.18, +0.08] |
| BC | shift clock input 1 h | -0.16 [-0.23, -0.10] | -0.11 [-0.15, -0.07] | -0.04 [-0.08, -0.01] | -0.05 [-0.09, -0.01] |
| BC | reweight recent days | -0.08 [-0.15, -0.01] | -0.09 [-0.22, +0.01] | -0.00 [-0.08, +0.07] | +0.00 [-0.13, +0.12] |
| AB | retrain | -0.01 [-0.05, +0.03] | +0.02 [-0.02, +0.06] | +0.02 [-0.03, +0.08] | -0.05 [-0.11, +0.00] |
| AB | shift clock input 1 h | -0.10 [-0.13, -0.08] | -0.10 [-0.13, -0.07] | -0.08 [-0.11, -0.06] | -0.04 [-0.07, -0.02] |
| AB | reweight recent days | -0.01 [-0.05, +0.04] | +0.03 [-0.02, +0.08] | -0.00 [-0.05, +0.05] | -0.02 [-0.07, +0.02] |

Damage to the untouched model on those same days:

| Region | 3 days | 7 days | 14 days | 28 days |
| --- | --- | --- | --- | --- |
| BC | -0.00 [-0.04, +0.03] | -0.01 [-0.05, +0.03] | -0.00 [-0.05, +0.04] | -0.02 [-0.06, +0.02] |
| AB | -0.01 [-0.03, +0.01] | -0.00 [-0.02, +0.02] | +0.01 [-0.02, +0.05] | -0.00 [-0.03, +0.02] |

As a share of the damage, only where the damage range lies above zero:

Nowhere: no damage range lies above zero, so no share is given.

**The same days for every repair**, from day 32 to 22 December. Damage left by then: AB: -0.01 [-0.03, +0.01]; BC: -0.01 [-0.05, +0.02].

| Region | Repair | 3 days | 7 days | 14 days | 28 days |
| --- | --- | --- | --- | --- | --- |
| BC | retrain | +0.01 [-0.07, +0.09] | -0.01 [-0.13, +0.11] | +0.05 [-0.04, +0.14] | -0.01 [-0.14, +0.10] |
| BC | shift clock input 1 h | -0.05 [-0.09, -0.01] | -0.05 [-0.09, -0.01] | -0.05 [-0.09, -0.01] | -0.05 [-0.09, -0.01] |
| BC | reweight recent days | -0.02 [-0.12, +0.07] | +0.04 [-0.06, +0.13] | +0.11 [+0.00, +0.22] | +0.00 [-0.11, +0.11] |
| AB | retrain | +0.00 [-0.04, +0.04] | -0.00 [-0.06, +0.04] | +0.03 [-0.03, +0.08] | -0.05 [-0.11, -0.00] |
| AB | shift clock input 1 h | -0.05 [-0.07, -0.02] | -0.05 [-0.07, -0.02] | -0.05 [-0.07, -0.02] | -0.05 [-0.07, -0.02] |
| AB | reweight recent days | +0.00 [-0.04, +0.04] | +0.01 [-0.05, +0.06] | -0.01 [-0.06, +0.05] | -0.03 [-0.07, +0.01] |

MLflow runs: 2016 `d7394657ba454e72a33bded354de144c`, 2017 `34a71691482f4c3eb0d7666d77a8ff5e`, 2018 `0c8275c5e32b4cc9bcd5d99efab21e44`, 2019 `8328e4d36325420cbb54c4160dcbc2a6`, 2020 `e00efc34e1e848989fbc86ef93cab99e`, 2021 `7f26715f233745ee9bfd86c8baa926c2`, 2022 `179d034a8be04f819f2bf71d0088a986`, 2023 `58166b6f550249faa9057b359123a733`, 2024 `26721b196a8540888a6ec5ff9dac9bbe`, 2025 `0525c7a97d7745f4a50ac2adad837373`

## 3. SIMULATED: days of new data versus error recovered (lightgbm, clock_sun inputs)

10 winters, 2016-2025. Points of MAPE recovered: positive is better. The gain the same repair makes in the real winter, where nothing broke, is taken off.

**The 14 days after each repair could go into use** (columns cover different days):

| Region | Repair | 3 days | 7 days | 14 days | 28 days |
| --- | --- | --- | --- | --- | --- |
| BC | retrain | +0.07 [-0.04, +0.18] | +0.05 [-0.03, +0.13] | +0.05 [-0.08, +0.18] | -0.03 [-0.12, +0.05] |
| BC | shift clock input 1 h | -0.19 [-0.27, -0.12] | -0.14 [-0.20, -0.09] | -0.06 [-0.11, -0.01] | -0.07 [-0.11, -0.02] |
| BC | reweight recent days | -0.01 [-0.07, +0.06] | +0.03 [-0.05, +0.10] | +0.09 [-0.01, +0.21] | -0.04 [-0.18, +0.09] |
| AB | retrain | -0.01 [-0.04, +0.03] | +0.00 [-0.04, +0.04] | +0.02 [-0.04, +0.07] | +0.03 [-0.02, +0.08] |
| AB | shift clock input 1 h | -0.12 [-0.15, -0.09] | -0.13 [-0.16, -0.10] | -0.11 [-0.14, -0.08] | -0.07 [-0.09, -0.04] |
| AB | reweight recent days | -0.03 [-0.08, +0.02] | +0.01 [-0.03, +0.05] | -0.03 [-0.09, +0.05] | +0.02 [-0.01, +0.07] |

Damage to the untouched model on those same days:

| Region | 3 days | 7 days | 14 days | 28 days |
| --- | --- | --- | --- | --- |
| BC | -0.00 [-0.03, +0.03] | -0.01 [-0.04, +0.01] | +0.03 [-0.02, +0.11] | -0.06 [-0.10, -0.02] |
| AB | -0.01 [-0.04, +0.01] | -0.02 [-0.04, +0.01] | +0.01 [-0.02, +0.05] | +0.02 [-0.01, +0.05] |

As a share of the damage, only where the damage range lies above zero:

Nowhere: no damage range lies above zero, so no share is given.

**The same days for every repair**, from day 32 to 22 December. Damage left by then: AB: +0.02 [-0.01, +0.04]; BC: -0.05 [-0.09, -0.01].

| Region | Repair | 3 days | 7 days | 14 days | 28 days |
| --- | --- | --- | --- | --- | --- |
| BC | retrain | +0.02 [-0.06, +0.11] | -0.04 [-0.15, +0.07] | +0.03 [-0.03, +0.10] | -0.02 [-0.10, +0.05] |
| BC | shift clock input 1 h | -0.07 [-0.10, -0.02] | -0.07 [-0.10, -0.02] | -0.07 [-0.10, -0.02] | -0.07 [-0.10, -0.02] |
| BC | reweight recent days | -0.04 [-0.12, +0.03] | -0.03 [-0.14, +0.07] | +0.00 [-0.09, +0.10] | -0.04 [-0.18, +0.09] |
| AB | retrain | +0.04 [-0.01, +0.11] | +0.01 [-0.03, +0.07] | +0.02 [-0.03, +0.07] | +0.02 [-0.02, +0.07] |
| AB | shift clock input 1 h | -0.07 [-0.09, -0.04] | -0.07 [-0.09, -0.04] | -0.07 [-0.09, -0.04] | -0.07 [-0.09, -0.04] |
| AB | reweight recent days | +0.02 [-0.03, +0.07] | +0.03 [-0.01, +0.09] | -0.01 [-0.07, +0.07] | +0.01 [-0.02, +0.05] |

MLflow runs: 2016 `49c9af0c97f14337b751e968e8c3de23`, 2017 `6c962527125049cb9a084e7b715487e0`, 2018 `2ccfbe9dbc4e44439f54dae7cb788d42`, 2019 `829560683b524fd5a32207a6fef43776`, 2020 `4175b162cc0e462a9e01bfce0abc2173`, 2021 `081bafdd4a9546cfb4e89f5db105fcf9`, 2022 `2113a347aeda47e3ac530b1d9f90aaf4`, 2023 `cb00e5d55f694fef99960f9c0f033772`, 2024 `aed238cfc2654251ab737cb53fef61e2`, 2025 `a27bf118c6ca43cf93081c4b7a5835b3`

## 3. SIMULATED: days of new data versus error recovered (tiny-net-stand-in, clock inputs)

10 winters, 2016-2025. Points of MAPE recovered: positive is better. The gain the same repair makes in the real winter, where nothing broke, is taken off.

**The 14 days after each repair could go into use** (columns cover different days):

| Region | Repair | 3 days | 7 days | 14 days | 28 days |
| --- | --- | --- | --- | --- | --- |
| BC | retrain | +0.00 [-0.00, +0.01] | -0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.00] | -0.00 [-0.01, +0.00] |
| BC | fine-tune last layer | -0.01 [-0.10, +0.08] | -0.03 [-0.06, +0.00] | -0.02 [-0.04, +0.01] | -0.02 [-0.05, +0.01] |
| BC | shift clock input 1 h | -0.56 [-0.68, -0.44] | -0.47 [-0.60, -0.34] | -0.36 [-0.50, -0.23] | -0.33 [-0.44, -0.24] |
| BC | reweight recent days | +0.00 [-0.02, +0.02] | -0.01 [-0.02, +0.01] | -0.01 [-0.02, +0.00] | -0.01 [-0.02, +0.01] |
| AB | retrain | -0.00 [-0.01, +0.00] | -0.01 [-0.02, -0.00] | -0.00 [-0.01, +0.00] | -0.00 [-0.01, +0.00] |
| AB | fine-tune last layer | +0.00 [-0.05, +0.04] | -0.01 [-0.03, +0.02] | -0.02 [-0.04, -0.00] | -0.02 [-0.04, -0.01] |
| AB | shift clock input 1 h | -0.35 [-0.42, -0.29] | -0.35 [-0.42, -0.27] | -0.29 [-0.37, -0.22] | -0.18 [-0.25, -0.11] |
| AB | reweight recent days | +0.00 [-0.01, +0.01] | +0.00 [-0.01, +0.01] | -0.01 [-0.02, +0.00] | -0.01 [-0.01, +0.00] |

Damage to the untouched model on those same days:

| Region | 3 days | 7 days | 14 days | 28 days |
| --- | --- | --- | --- | --- |
| BC | -0.01 [-0.03, +0.01] | -0.01 [-0.03, +0.00] | -0.02 [-0.04, -0.00] | -0.01 [-0.03, +0.00] |
| AB | +0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.01] | -0.01 [-0.02, +0.01] | -0.02 [-0.03, -0.00] |

As a share of the damage, only where the damage range lies above zero:

Nowhere: no damage range lies above zero, so no share is given.

**The same days for every repair**, from day 32 to 22 December. Damage left by then: AB: -0.02 [-0.03, -0.00]; BC: -0.01 [-0.03, +0.01].

| Region | Repair | 3 days | 7 days | 14 days | 28 days |
| --- | --- | --- | --- | --- | --- |
| BC | retrain | -0.00 [-0.01, +0.00] | -0.01 [-0.01, -0.00] | -0.01 [-0.01, -0.00] | -0.00 [-0.01, +0.00] |
| BC | fine-tune last layer | +0.05 [-0.02, +0.12] | +0.01 [-0.03, +0.05] | +0.00 [-0.02, +0.03] | -0.02 [-0.04, +0.01] |
| BC | shift clock input 1 h | -0.30 [-0.39, -0.22] | -0.30 [-0.39, -0.22] | -0.30 [-0.39, -0.22] | -0.30 [-0.39, -0.22] |
| BC | reweight recent days | +0.01 [-0.01, +0.03] | +0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.01] | -0.01 [-0.02, +0.01] |
| AB | retrain | -0.00 [-0.01, +0.00] | -0.00 [-0.01, +0.00] | -0.01 [-0.01, +0.00] | -0.00 [-0.01, +0.00] |
| AB | fine-tune last layer | +0.01 [-0.03, +0.05] | -0.02 [-0.05, +0.01] | -0.01 [-0.03, +0.01] | -0.02 [-0.04, -0.01] |
| AB | shift clock input 1 h | -0.18 [-0.25, -0.12] | -0.18 [-0.25, -0.12] | -0.18 [-0.25, -0.12] | -0.18 [-0.25, -0.12] |
| AB | reweight recent days | -0.00 [-0.01, +0.00] | -0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.00] | -0.01 [-0.01, +0.00] |

MLflow runs: 2016 `d6e4939dfaeb4723915862b4dc4485a7`, 2017 `1e5ebacefd29493c981e278c5c2d96d1`, 2018 `439ff6bb5d9f40f2a079c048572eb015`, 2019 `46886beb115448509d32534593317d29`, 2020 `9f55180f577a4073ade1a5a272370f25`, 2021 `f735463575b949949d7b7f44695f59d1`, 2022 `6e83c17c9f384c20a803aeef819b2463`, 2023 `e0fcde2c860c4fb494f411b09c170c1f`, 2024 `88dd2f56e5274fb1964e9041bf7338a2`, 2025 `0da81d13c24c413d9c1098ee90fa26b1`

## 4. Drift alarm (lightgbm, clock inputs)

CUSUM on daily error next to the 56 days ending 15 days earlier. Each year's threshold is the lowest that gave at most 1 false alarm per region-year on earlier years only. Delay runs from midnight of the change to the publication of the day that rang.

| Region | Years judged | False alarms per normal year | Worst year | Rang within 28 days, SIMULATED change | Rang within 28 days, real winter |
| --- | --- | --- | --- | --- | --- |
| AB | 2016-2025 | 0.60 | 1 | 0 of 10 | 0 of 10 |
| BC | 2016-2025 | 1.09 | 2 | 1 of 10, median 3 days | 1 of 10, median 3 days |
| ON_EX_NW | 2016-2025 | 0.85 | 1 | not changed | 0 of 10 |

The last column is the honest comparison: alarms in those same weeks when nothing had changed.

<details><summary>Every year (delays in days, to 31 December)</summary>

| year | region | threshold | false_alarms | delay_simulated | delay_real |
| --- | --- | --- | --- | --- | --- |
| 2016 | AB | 21.0 | 1 | none | none |
| 2016 | BC | 21.0 | 1 | 45 | 46 |
| 2016 | ON_EX_NW | 21.0 | 1 | none | none |
| 2017 | AB | 24.5 | 0 | none | none |
| 2017 | BC | 24.5 | 0 | none | none |
| 2017 | ON_EX_NW | 24.5 | 0 | none | none |
| 2018 | AB | 20.0 | 0 | none | none |
| 2018 | BC | 20.0 | 1 | none | none |
| 2018 | ON_EX_NW | 20.0 | 1 | none | none |
| 2019 | AB | 20.0 | 0 | none | none |
| 2019 | BC | 20.0 | 0 | none | none |
| 2019 | ON_EX_NW | 20.0 | 1 | none | none |
| 2020 | AB | 19.0 | 0 | none | none |
| 2020 | BC | 19.0 | 1 | none | none |
| 2020 | ON_EX_NW | 19.0 | 1 | none | none |
| 2021 | AB | 19.0 | 0 | none | none |
| 2021 | BC | 19.0 | 2 | 32 | 32 |
| 2021 | ON_EX_NW | 19.0 | 1 | none | none |
| 2022 | AB | 19.0 | 1 | 54 | 54 |
| 2022 | BC | 19.0 | 2 | 29 | 29 |
| 2022 | ON_EX_NW | 19.0 | 0 | none | none |
| 2023 | AB | 20.0 | 1 | none | none |
| 2023 | BC | 20.0 | 1 | 3 | 3 |
| 2023 | ON_EX_NW | 20.0 | 0 | none | none |
| 2024 | AB | 19.0 | 1 | none | none |
| 2024 | BC | 19.0 | 1 | none | none |
| 2024 | ON_EX_NW | 19.0 | 1 | none | none |
| 2025 | AB | 20.0 | 1 | none | none |
| 2025 | BC | 20.0 | 0 | none | none |
| 2025 | ON_EX_NW | 20.0 | 1 | none | none |

</details>

MLflow runs: 2013 `e37c4adb89794689baec3218aa68dff2`, 2014 `2d7ceae88cc347c68d99f0df2a58fd15`, 2015 `7330f6875b3b4315a7c8270468f8ba45`, 2016 `41b1c11c179e4e778bbf762c192b9a78`, 2017 `0a9b3abcfd6d444d98b8ed4d40a86832`, 2018 `0d8fe9a454b54c41b644460fb4512efe`, 2019 `374a97ac3aaa463cbe92f31accc82c6e`, 2020 `a4bbb9da6cac405e8d708b927ff1348f`, 2021 `e11d6044ab704b6ab3993b8f9e0dca99`, 2022 `9ba4a371bb3a4a828658f4bbcb01b873`, 2023 `7b636292605b43c997c1834f0bd9426c`, 2024 `b2b45695350942ccaaf1d2350b72c3b9`, 2025 `3cf4b022cc354302b690b9ddef913632`

## 4. Drift alarm (lightgbm, clock_sun inputs)

CUSUM on daily error next to the 56 days ending 15 days earlier. Each year's threshold is the lowest that gave at most 1 false alarm per region-year on earlier years only. Delay runs from midnight of the change to the publication of the day that rang.

| Region | Years judged | False alarms per normal year | Worst year | Rang within 28 days, SIMULATED change | Rang within 28 days, real winter |
| --- | --- | --- | --- | --- | --- |
| AB | 2016-2025 | 0.60 | 1 | 0 of 10 | 0 of 10 |
| BC | 2016-2025 | 1.09 | 2 | 2 of 10, median 6 days | 2 of 10, median 6 days |
| ON_EX_NW | 2016-2025 | 0.72 | 1 | not changed | 0 of 10 |

The last column is the honest comparison: alarms in those same weeks when nothing had changed.

<details><summary>Every year (delays in days, to 31 December)</summary>

| year | region | threshold | false_alarms | delay_simulated | delay_real |
| --- | --- | --- | --- | --- | --- |
| 2016 | AB | 23.5 | 1 | none | none |
| 2016 | BC | 23.5 | 1 | 47 | 47 |
| 2016 | ON_EX_NW | 23.5 | 1 | none | none |
| 2017 | AB | 23.5 | 0 | none | none |
| 2017 | BC | 23.5 | 0 | none | none |
| 2017 | ON_EX_NW | 23.5 | 0 | none | none |
| 2018 | AB | 20.5 | 0 | none | none |
| 2018 | BC | 20.5 | 1 | none | none |
| 2018 | ON_EX_NW | 20.5 | 0 | none | none |
| 2019 | AB | 20.5 | 0 | none | none |
| 2019 | BC | 20.5 | 0 | none | none |
| 2019 | ON_EX_NW | 20.5 | 1 | none | none |
| 2020 | AB | 20.0 | 0 | none | none |
| 2020 | BC | 20.0 | 1 | 7 | 7 |
| 2020 | ON_EX_NW | 20.0 | 1 | none | none |
| 2021 | AB | 20.0 | 0 | none | none |
| 2021 | BC | 20.0 | 2 | 31 | 32 |
| 2021 | ON_EX_NW | 20.0 | 1 | none | none |
| 2022 | AB | 20.0 | 1 | 53 | 55 |
| 2022 | BC | 20.0 | 2 | 30 | 29 |
| 2022 | ON_EX_NW | 20.0 | 0 | none | none |
| 2023 | AB | 20.0 | 1 | none | none |
| 2023 | BC | 20.0 | 1 | 5 | 5 |
| 2023 | ON_EX_NW | 20.0 | 0 | none | none |
| 2024 | AB | 20.0 | 1 | none | none |
| 2024 | BC | 20.0 | 1 | none | none |
| 2024 | ON_EX_NW | 20.0 | 1 | none | none |
| 2025 | AB | 20.0 | 1 | none | none |
| 2025 | BC | 20.0 | 0 | none | none |
| 2025 | ON_EX_NW | 20.0 | 1 | none | none |

</details>

MLflow runs: 2013 `b859083be3ad4c72acc3639984482b8d`, 2014 `3251dc945bdc4b4cbcc2d5c0c9156e6a`, 2015 `ab64defc988541b2825e3186219cb3e0`, 2016 `f0afd008eb374c2ca775e267a8c47c53`, 2017 `3dfc860613b540ca8b9fa8c94f93880b`, 2018 `0415b85af9d8455ba1b8364073bd27eb`, 2019 `1c75a08fabbf4610896c567ab8bd94bf`, 2020 `8530428cbef340239aa32895c909f2b4`, 2021 `d2eb84b0f39a4d35afa647393c19fb43`, 2022 `b0af5582fce14872b786ac9c07d8997c`, 2023 `a79a90eb37ac477cb138325743836211`, 2024 `694de2a82a9b476dbb0b3f7c5298a953`, 2025 `b42ff31f9d7d4c5e8cefa519e66ef502`

## 5. Real past Novembers: the normal-year check

Rise in MAPE from the 28 days before the change to the 28 after, minus Ontario's, in points. Every region changed its clocks, so this is how big the difference gets with no law change. A 2026 value inside these limits is not evidence of a break.

| model | feature_set | region | years | lowest | median | highest | years whose own 95% range left out zero |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | clock | AB | 10 | -1.3 | -0.27 | 0.82 | 4 |
| lightgbm | clock | BC | 10 | -2.25 | 0.0 | 1.55 | 2 |
| same-hour-last-week | clock | AB | 16 | -1.95 | 0.13 | 2.03 | 1 |
| same-hour-last-week | clock | BC | 16 | -2.32 | 1.16 | 5.49 | 5 |
| same-hour-yesterday | clock | AB | 16 | -1.18 | 1.04 | 2.6 | 4 |
| same-hour-yesterday | clock | BC | 16 | -2.41 | 0.67 | 3.16 | 6 |

### lightgbm, clock inputs

| Year | Ontario jump | BC jump | BC minus Ontario | AB jump | AB minus Ontario | MLflow run |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | +0.58 | +0.56 | -0.02 [-0.85, +0.83] | +0.14 | -0.44 [-1.53, +0.51] | `b42e338607144c33a482c4f029743f4d` |
| 2017 | +0.61 | -0.44 | -1.05 [-2.83, +0.78] | -0.09 | -0.70 [-1.63, +0.25] | `bd847602ca784835ae70c0c19e7f2612` |
| 2018 | -0.19 | +0.74 | +0.93 [+0.09, +1.79] | +0.12 | +0.31 [-0.48, +1.25] | `54005da2c15849299cfcbbc88986227a` |
| 2019 | +1.09 | +0.31 | -0.78 [-2.47, +1.00] | +0.11 | -0.98 [-1.75, -0.16] | `ec4a0a689c6047a38a42d24b7f27cdf1` |
| 2020 | +1.28 | -0.96 | -2.25 [-4.79, -0.09] | -0.01 | -1.30 [-2.35, -0.36] | `32fe4cabcb724633bd1917be30c55a0a` |
| 2021 | -0.24 | +1.23 | +1.48 [-0.14, +3.54] | +0.58 | +0.82 [+0.10, +1.55] | `80430780f70642e88371f646b55ba113` |
| 2022 | +0.47 | +2.02 | +1.55 [-1.36, +4.15] | +0.38 | -0.10 [-1.17, +0.86] | `f4de8f64f5a34594989d969c40c4ed82` |
| 2023 | +0.65 | -0.96 | -1.61 [-3.65, +0.09] | +0.12 | -0.53 [-1.01, -0.09] | `75e82e7f1e01473e9ac888974f1acde1` |
| 2024 | +0.21 | +0.24 | +0.03 [-1.34, +1.36] | +0.20 | -0.02 [-0.97, +0.96] | `cc417d04f9554023a34264b8436d8bbd` |
| 2025 | -0.71 | -0.61 | +0.10 [-1.52, +2.03] | -0.04 | +0.68 [-0.44, +2.03] | `8e1773eb94ae4aa29148bf3c5c774a71` |

<details><summary>By hour of day: median year (lowest to highest year)</summary>

| Local hour | BC minus Ontario | AB minus Ontario |
| --- | --- | --- |
| 0 | -0.81 (-2.71 to +1.37) | -0.89 (-1.75 to +0.48) |
| 1 | -0.93 (-2.83 to +1.50) | -0.77 (-1.70 to +0.38) |
| 2 | -0.83 (-2.82 to +1.29) | -0.90 (-2.03 to +0.64) |
| 3 | -0.81 (-2.96 to +2.01) | -0.89 (-2.30 to +0.26) |
| 4 | -0.77 (-2.99 to +2.32) | -0.71 (-2.16 to +0.43) |
| 5 | -0.43 (-3.19 to +1.30) | -0.89 (-2.23 to +0.75) |
| 6 | +0.32 (-2.81 to +1.44) | -0.78 (-2.13 to +1.55) |
| 7 | +0.06 (-2.65 to +1.76) | -0.27 (-1.75 to +0.71) |
| 8 | -0.02 (-3.05 to +2.25) | -0.04 (-1.71 to +0.60) |
| 9 | -0.10 (-3.31 to +1.85) | -0.08 (-1.93 to +1.29) |
| 10 | +0.16 (-3.36 to +2.37) | +0.16 (-2.09 to +1.72) |
| 11 | +0.61 (-2.92 to +2.79) | +0.12 (-2.04 to +2.21) |
| 12 | +0.75 (-2.22 to +2.83) | +0.19 (-1.82 to +2.10) |
| 13 | +0.89 (-1.51 to +2.76) | -0.00 (-1.21 to +2.08) |
| 14 | +1.05 (-0.76 to +2.94) | +0.32 (-0.39 to +2.31) |
| 15 | +0.96 (-0.34 to +3.20) | +0.68 (-0.62 to +2.71) |
| 16 | +0.90 (-1.11 to +2.36) | +0.55 (-0.22 to +2.90) |
| 17 | +0.15 (-1.95 to +1.13) | -0.06 (-1.15 to +1.67) |
| 18 | +0.04 (-2.23 to +1.48) | -0.35 (-1.31 to +1.28) |
| 19 | -0.05 (-1.89 to +1.78) | -0.11 (-1.23 to +0.87) |
| 20 | -0.15 (-2.34 to +1.87) | -0.23 (-1.18 to +0.59) |
| 21 | -0.32 (-2.47 to +2.08) | -0.35 (-1.89 to +0.48) |
| 22 | -0.26 (-2.92 to +1.95) | -0.45 (-2.06 to +0.55) |
| 23 | -0.44 (-2.44 to +1.86) | -0.59 (-2.02 to +0.22) |

</details>

### same-hour-last-week, clock inputs

| Year | Ontario jump | BC jump | BC minus Ontario | AB jump | AB minus Ontario | MLflow run |
| --- | --- | --- | --- | --- | --- | --- |
| 2010 | -0.50 | +4.99 | +5.49 [+1.68, +10.40] | +1.53 | +2.03 [+0.18, +4.05] | `cb35fdc15e814f97b2386b100616cdea` |
| 2011 | +0.52 | +1.87 | +1.36 [-1.58, +4.42] | +0.82 | +0.30 [-0.71, +1.39] | `c03ef1c68c124879a75a93cfbd3e8a40` |
| 2012 | +0.45 | -0.02 | -0.47 [-4.44, +3.29] | +0.43 | -0.02 [-2.32, +2.05] | `af8d615a32534b73ad5b090db0c7a7cb` |
| 2013 | +0.33 | +3.82 | +3.49 [+1.25, +6.05] | -0.36 | -0.69 [-2.73, +1.33] | `a394e8feef094ffc9f2146d4612a7d58` |
| 2014 | -0.24 | +4.76 | +5.00 [+2.45, +7.69] | +1.16 | +1.40 [-0.72, +3.30] | `bea45c843eb3440bbd3d4ed10252215f` |
| 2015 | -0.78 | +3.27 | +4.05 [+2.45, +5.70] | -0.50 | +0.28 [-1.98, +2.35] | `8adb7f1df3c24deb94ec18a0cb40dd8f` |
| 2016 | +0.02 | +1.06 | +1.04 [-1.81, +3.99] | +0.10 | +0.08 [-1.99, +2.04] | `404a257daf4e4a968b42cf547d7b2c85` |
| 2017 | +0.03 | +1.53 | +1.49 [-1.92, +5.08] | -0.70 | -0.74 [-3.33, +1.74] | `f4ab36ae147a4767bebc56d7f9fb7560` |
| 2018 | -0.97 | +1.55 | +2.51 [+0.98, +3.98] | +0.51 | +1.48 [-0.16, +2.94] | `10b777a80515465e8fa7a9f17e9366bf` |
| 2019 | +1.32 | -0.50 | -1.82 [-5.00, +1.36] | +0.38 | -0.94 [-2.99, +1.05] | `2c9b5bdfa4654544abd4d8fb86c25149` |
| 2020 | +1.18 | -1.14 | -2.32 [-6.07, +0.86] | -0.77 | -1.95 [-4.09, +0.07] | `9cd7ff0f00d84c179ee67446b5d41a57` |
| 2021 | +0.23 | +0.60 | +0.36 [-1.85, +2.60] | -0.10 | -0.33 [-1.82, +1.19] | `f878d6e68f974854809441672f6d9570` |
| 2022 | +1.77 | +3.03 | +1.27 [-4.21, +6.97] | +1.36 | -0.41 [-4.10, +2.93] | `44a1ba09275f421e85aa4b00143db9aa` |
| 2023 | -0.80 | -1.74 | -0.94 [-6.86, +4.44] | -0.61 | +0.18 [-3.68, +4.24] | `356fc21dead4463988292613d3474a02` |
| 2024 | +0.20 | +0.84 | +0.64 [-1.50, +3.25] | +0.98 | +0.78 [-1.16, +2.80] | `950166e83d27473d886d4bb2928510ce` |
| 2025 | -0.96 | -0.18 | +0.78 [-1.63, +3.09] | +0.46 | +1.42 [-0.91, +3.78] | `f7ab1ec9136e4e9aaeb309e2ce01d737` |

<details><summary>By hour of day: median year (lowest to highest year)</summary>

| Local hour | BC minus Ontario | AB minus Ontario |
| --- | --- | --- |
| 0 | +0.29 (-4.47 to +5.87) | -0.21 (-3.37 to +2.85) |
| 1 | +0.14 (-4.85 to +6.40) | -0.28 (-3.69 to +2.98) |
| 2 | +0.19 (-5.01 to +5.64) | -0.69 (-3.71 to +2.88) |
| 3 | +0.33 (-5.11 to +6.06) | -0.68 (-4.08 to +3.06) |
| 4 | +0.64 (-5.29 to +5.96) | -0.58 (-3.80 to +2.95) |
| 5 | +1.10 (-5.17 to +6.09) | -0.12 (-3.67 to +3.12) |
| 6 | +1.78 (-3.84 to +6.56) | +0.26 (-3.24 to +3.08) |
| 7 | +1.88 (-3.50 to +6.12) | +0.54 (-1.77 to +3.10) |
| 8 | +1.73 (-3.98 to +6.13) | +0.14 (-2.64 to +2.03) |
| 9 | +0.89 (-3.99 to +5.13) | +0.08 (-3.08 to +1.70) |
| 10 | +1.37 (-4.16 to +5.27) | +0.26 (-3.57 to +1.88) |
| 11 | +1.78 (-4.24 to +5.71) | +0.64 (-4.01 to +2.89) |
| 12 | +1.46 (-3.89 to +5.57) | +0.31 (-3.94 to +3.11) |
| 13 | +1.14 (-2.50 to +5.60) | +0.41 (-2.82 to +3.17) |
| 14 | +1.88 (-1.60 to +5.71) | +1.06 (-1.83 to +3.47) |
| 15 | +2.32 (-0.36 to +5.63) | +1.47 (-0.44 to +3.95) |
| 16 | +2.30 (-0.15 to +6.01) | +1.47 (-0.68 to +3.72) |
| 17 | +1.04 (-1.82 to +5.70) | +1.04 (-1.69 to +3.29) |
| 18 | +1.15 (-2.22 to +5.84) | +0.54 (-2.34 to +2.39) |
| 19 | +1.29 (-1.39 to +5.35) | +0.47 (-1.79 to +1.90) |
| 20 | +1.01 (-1.56 to +5.21) | +0.27 (-1.33 to +1.75) |
| 21 | +0.81 (-2.12 to +4.94) | +0.26 (-1.64 to +1.86) |
| 22 | +0.80 (-2.36 to +5.38) | -0.02 (-1.93 to +2.03) |
| 23 | +0.64 (-2.57 to +5.68) | -0.25 (-2.39 to +2.66) |

</details>

### same-hour-yesterday, clock inputs

| Year | Ontario jump | BC jump | BC minus Ontario | AB jump | AB minus Ontario | MLflow run |
| --- | --- | --- | --- | --- | --- | --- |
| 2010 | -1.25 | +1.91 | +3.16 [+0.59, +5.84] | +0.40 | +1.65 [+0.53, +2.83] | `d6241dda7c7f4d8985385abde941b21f` |
| 2011 | +0.77 | -0.12 | -0.89 [-3.49, +1.59] | +0.13 | -0.65 [-1.99, +0.71] | `83940349faa448f198f6f96878e6f01a` |
| 2012 | +0.32 | +0.06 | -0.27 [-2.66, +1.96] | +0.18 | -0.15 [-1.62, +1.36] | `8642f4fa421f4c99aa0113cd7b72197c` |
| 2013 | +0.54 | +0.95 | +0.41 [-2.17, +2.81] | -0.14 | -0.68 [-2.76, +1.30] | `1da231f0779c4c068f6387335a294600` |
| 2014 | -1.39 | +1.20 | +2.59 [+1.26, +4.20] | +0.11 | +1.49 [-0.06, +3.01] | `62aacd398afc4af88535f6c82490cc77` |
| 2015 | -0.79 | +0.00 | +0.79 [-1.21, +2.59] | +0.19 | +0.98 [-0.92, +2.96] | `458ef155ee0a475fb6e57ed17d439aba` |
| 2016 | -2.15 | -0.42 | +1.73 [+0.14, +3.29] | +0.20 | +2.36 [+0.76, +4.13] | `5f6021f8d5df44b29756c4144196b836` |
| 2017 | -0.16 | -0.58 | -0.42 [-2.61, +2.04] | -0.17 | -0.01 [-1.47, +1.52] | `b277179d318e40adb83e5c7ccc4fa9d3` |
| 2018 | +0.14 | +0.93 | +0.79 [-2.22, +3.93] | +0.18 | +0.04 [-2.32, +2.72] | `0ac7436436174253b1d36e7643bb6bb8` |
| 2019 | -0.73 | -0.52 | +0.21 [-2.91, +3.23] | -0.02 | +0.71 [-1.30, +2.56] | `3f142897151f49dc9723d130dcc3e07e` |
| 2020 | +1.21 | -1.20 | -2.41 [-4.19, -0.55] | +0.02 | -1.18 [-2.50, +0.02] | `f361ea33fadf49888064b2a0f6f9243f` |
| 2021 | -2.40 | +0.51 | +2.92 [+1.43, +4.31] | +0.20 | +2.60 [+1.54, +3.58] | `9c14ae8210414cd78e1bc8e92a7253a4` |
| 2022 | -1.50 | +0.14 | +1.63 [-1.02, +4.47] | +0.55 | +2.05 [+0.18, +4.22] | `702c862205ea4fa5b411e6b438023791` |
| 2023 | -0.79 | -0.23 | +0.55 [-1.87, +2.77] | +0.33 | +1.12 [-0.43, +2.89] | `77263477dff84fe8bbc7eb9b1ec87b2a` |
| 2024 | -1.05 | -1.27 | -0.22 [-1.21, +0.87] | +0.06 | +1.11 [-0.10, +2.30] | `29a39a844b714d51a8bba762c6fa9531` |
| 2025 | -1.39 | +0.70 | +2.09 [+0.70, +3.76] | -0.01 | +1.38 [-0.25, +3.07] | `b7e27937f1c141a1804f2dc3106a8738` |

<details><summary>By hour of day: median year (lowest to highest year)</summary>

| Local hour | BC minus Ontario | AB minus Ontario |
| --- | --- | --- |
| 0 | +0.40 (-3.20 to +3.63) | -0.05 (-1.96 to +1.54) |
| 1 | +0.44 (-3.43 to +4.46) | -0.13 (-2.06 to +1.52) |
| 2 | +0.25 (-3.44 to +4.15) | -0.25 (-2.56 to +1.37) |
| 3 | +0.28 (-3.40 to +3.88) | -0.30 (-2.37 to +1.23) |
| 4 | +0.47 (-3.48 to +3.43) | -0.13 (-2.21 to +1.71) |
| 5 | +0.91 (-3.30 to +2.44) | +0.23 (-1.88 to +2.87) |
| 6 | +0.78 (-4.07 to +2.68) | +1.21 (-1.51 to +2.81) |
| 7 | -0.08 (-4.42 to +3.58) | +2.03 (-1.07 to +3.57) |
| 8 | +0.24 (-3.12 to +2.78) | +1.98 (-0.31 to +3.30) |
| 9 | +0.44 (-2.17 to +3.71) | +1.50 (-0.32 to +3.56) |
| 10 | +0.61 (-1.60 to +4.76) | +0.96 (-0.09 to +3.89) |
| 11 | +0.45 (-0.96 to +4.24) | +0.39 (-0.36 to +4.70) |
| 12 | +0.41 (-1.83 to +3.48) | +0.44 (-0.98 to +4.18) |
| 13 | +0.63 (-2.32 to +3.66) | +0.86 (-1.14 to +4.64) |
| 14 | +1.01 (-1.85 to +3.67) | +0.86 (-0.71 to +4.35) |
| 15 | +1.62 (-1.99 to +4.34) | +1.31 (-0.72 to +4.52) |
| 16 | +1.73 (-2.21 to +5.08) | +1.28 (-1.15 to +4.18) |
| 17 | +0.59 (-1.60 to +4.58) | +1.05 (-1.55 to +2.80) |
| 18 | +0.81 (-2.50 to +4.97) | +1.24 (-2.49 to +3.02) |
| 19 | +0.83 (-2.44 to +4.78) | +1.37 (-1.22 to +3.39) |
| 20 | +0.88 (-3.38 to +4.71) | +1.40 (-1.97 to +3.63) |
| 21 | +0.96 (-3.23 to +5.19) | +1.02 (-1.97 to +3.20) |
| 22 | +0.72 (-3.19 to +5.25) | +0.44 (-1.92 to +2.88) |
| 23 | +0.63 (-3.55 to +4.70) | +0.36 (-2.07 to +2.41) |

</details>

## Limits

- The size of the simulated effect rests on a fitted split of demand into habit and sun. It is an assumption, not a measurement.
- The "14 days after" and "days since the change" tables, and the sun and UTC inputs, were added after earlier results showed almost no damage from day 32 on with clock inputs.
- Repair settings (share of repeated days, tuning steps, learning rate) were fixed in advance and not tuned. Better ones may exist.
- `tiny-net-stand-in` is a small network that exercises the last-layer repair. It is not one of the project's compared models.
- LightGBM ran with lighter settings and 5 training years here to keep the runs affordable; its scores aren't comparable with those in other result files.
- The alarm can't watch the first ten weeks of a year while its reference fills.
