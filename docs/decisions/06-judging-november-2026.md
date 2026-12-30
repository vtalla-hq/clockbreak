# 6. How November 2026 is judged, written before it is opened

Written on 28 December 2026. The change has already happened, and Last Clock Change has published its own result on the
size of demand ("too early to tell"). No forecast error for November 2026 had been computed in this repo.

**Question 1: did forecasts get worse because the clocks stayed put?**
- Measure: a region's rise in MAPE from the 28 days before 1 November to the 28 after, minus Ontario's rise.
- **Main number:** that measure for BC and for Alberta, averaged over the three models trained here (LightGBM, the
  Transformer, the PyTorch network from `src/model`), told only the clock hour, seeds averaged.
- **Yardstick:** the same number for each November from 2016 to 2025, when every region changed its clocks.
- **Rule.** Above all ten: "worse than in any of the ten ordinary Novembers". Otherwise: "within what ordinary Novembers
  show", which is not proof that nothing broke. With ten years, chance alone puts a region above all ten 1 time in 11.
- Shown beside it, and not used for the verdict: every model alone, both input sets, the first 7 days alone, each hour of
  the day.

**Question 2: which repair helped?**
- Retrain, reweight recent days, tune the last layer (neural network only) and shift the clock input by an hour, with 3, 7,
  14 or 28 days of new data. Models: LightGBM with the lighter settings already used on past winters, and the PyTorch network.
- Measure: points of MAPE gained over doing nothing, on the 14 days after each repair could go into use.
- **Yardstick:** what the same repair gained in ordinary winters from 2016 to 2025. A repair counts as helping with the
  clock change only if its gain is above all ten.
- Shifting the clock input changes nothing in an ordinary year, so it has no yardstick. It gets its own 95% range, from
  resampled weeks, and that is rough.
- "Percent of lost accuracy recovered" is given only for a region where question 1 says "worse than any". It is the gain
  divided by that region's main number. (Definition added later the same day, still before opening.)

**Known weak points**
- Settings were chosen on January to October 2026, which includes the 28 days before the change. That can make "before"
  look slightly too good and the 2026 rise slightly too big. Past years don't have this problem.
- The Transformer has one seed for 2016 to 2023 and three after that.
- Many side numbers are shown. Some will look unusual by chance.

Any change after November 2026 is opened goes below, with a date and a reason.

**Opened on 29 December 2026**, from commit ed2837b. Results: [RESULTS_2026.md](../RESULTS_2026.md). No changes to the rules since. After
opening, `real_change.py` was changed once, to list the models in the report's usual order. No number moved.
