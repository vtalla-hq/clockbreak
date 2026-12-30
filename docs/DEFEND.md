# Defend it: 20 questions about this code

Practise aloud, with the file open at the line given. Line numbers were checked when this page was written; if the code
moved, search for the function name.

## The idea

**1. What did you test, in one sentence?**
Whether models that forecast tomorrow's electricity demand get worse when a region stops changing its clocks, and how fast they can be
repaired.
`README.md:3`

**2. What did you find?**
No clear sign that forecasts broke. Beyond Ontario's rise, BC's error rose by 0.49 points and Alberta's fell by 0.74. Both sit inside
what ten ordinary Novembers show. No repair stood out either.
`docs/RESULTS_2026.md`

**3. So is it "nothing happened"?**
No. It's "too noisy to see anything small". To stand out, a break had to be about 1.5 points in BC or 1 point in Alberta above a
typical year. Half a point would be invisible. The rules and settings were committed before the data was opened, so nobody could pick
a kinder reading afterwards.
`docs/decisions/06-judging-november-2026.md`

**4. Could your simulation be too weak to break anything?**
It could, and I say so. It can't include people changing their habits. I checked one part: in all 15 past years the fitted habits
matched the real clock better than the old one, in every region.
`src/adapt/simulate.py:13`, `docs/RESULTS_ADAPT.md:25`

## Fair forecasting

**5. How do you make sure the model doesn't see the future?**
Forecasts are issued at 18:00 the day before, and only demand already published by then is allowed. Each region has its own delay. All
demand goes through one class that enforces it.
`src/clockbreak/windows.py:113`, `src/clockbreak/config.py:18`

**6. How would you know if it leaked anyway?**
A check wrecks every value that wasn't published yet and forecasts again. If any forecast moves, the run fails. It tries three
windows per region, so a leak that only shows up in rare windows could get past.
`src/clockbreak/leakage.py:29`, `src/clockbreak/leakage.py:21`

**7. Why do windows start at local midnight?**
If they started at a fixed UTC hour, the position in the window would tell a clock-only model the UTC time. The comparison between
the two input sets would be spoiled.
`docs/CONTRACT.md:38`

**8. Why is Ontario the control, and why without the Northwest?**
Ontario kept changing its clocks. Part of its Northwest stopped, so that zone is subtracted.
`src/clockbreak/data.py:57`

**9. BC's error rose more than Ontario's. Is that proof of a break?**
Not alone. In November 2025, when nothing unusual happened, the gap for a simple baseline was already 2.09 points with a range above
zero. I compare 2026 with ten ordinary Novembers, and BC came 4th of 11.
`docs/RESULTS.md`, `src/adapt/real_change.py`

**10. How do you get the ranges?**
I resample whole weeks of days, not single hours, because hours next to each other aren't independent. 28 days is only four
blocks, so the ranges are rough.
`src/clockbreak/metrics.py:32`

## The models

**11. Why these models?**
Two rules of thumb as the bar, LightGBM as the usual strong choice for tables, a small Transformer, a temporal CNN, and Chronos,
which was trained by someone else. If all of them behave the same way, the result isn't about one design.
`src/baselines/gbm.py:28`, `src/baselines/pretrained.py:23`

**12. Could Chronos have seen your test data in training?**
Possibly, for older years. Its card gives a cutoff of January 2025, so only November 2025 and later are certainly new to it.
`src/baselines/pretrained.py:3`

**13. Walk me through your network and training loop.**
It's a temporal CNN. Eight convolution layers with growing gaps read all 14 days at once, faster than an LSTM stepping through
them. Their last state is joined with each future hour's features, and a small network gives one forecast per hour. Training is forward, loss,
backward, step; the weights from the best epoch on held-out days are kept.
`src/model/network.py:16`, `src/model/train.py:24`

**14. Your training stops halfway. What do you save?**
The network, the optimiser, the losses, the best weights so far and the epoch. Without the optimiser's running averages the resumed
run differs from an unbroken one, and a test compares the two. The file is swapped in whole, so a stop while writing can't damage it.
`src/model/train.py:42`, `tests/model/test_scratch.py`

## Repairs and the alarm

**15. Which repairs did you compare?**
Retraining, giving recent days more weight, tuning only the last layer, and shifting the clock input by an hour. Each got 3, 7, 14 or 28
days of new data. In 2026 a repair counts only if it gained more than in all ten ordinary
winters.
`src/adapt/repair.py:25`, `src/adapt/repair.py:80`

**16. How does the drift alarm work, and does it?**
It adds up how much worse than usual each day is and rings above a limit. The limit is set on earlier years to allow about one false
alarm a year. It met that roughly, and it missed almost every simulated change, because there was almost nothing to catch.
`src/adapt/drift.py:32`, `src/adapt/drift.py:49`

## Honesty

**17. How can you show a forecast was made in advance?**
Each forecast is one git commit, made before its day starts and never changed. A check goes through the history and drops any file that
breaks the rule. Commit times come from my own computer, so real proof needs the outside record on GitHub.
`api/record.py:123`, `api/README.md:37`

**18. Did you tune on the test data?**
Settings were picked on January to October 2026, and scores for those months are marked as flattering. November 2026 couldn't be
loaded without `--unseal`, and that was used once, after the rules, settings and code were committed and reviewed. One overlap is left: the
28 days before the change are part of those months, so 2026's rise may look slightly too big.
`src/clockbreak/evaluate.py:31`, `src/clockbreak/data.py:40`

**19. What breaks first under load?**
The web service on one CPU kept up with 100 requests a second and topped out near 165; after that people wait. It serves saved files
and never runs a model on request, so I would add a cache in front before anything else.
`infra/loadtest/RESULTS.md:13`, `api/app.py:63`

**20. Did AI write this, and what would you do differently?**
Say it plainly: yes. Claude Code agents wrote most of it, including the PyTorch model. I chose the question, directed the work and can
explain it. Differently: I would add archived weather forecasts. Temperature drives demand, and leaving it out makes every model worse
than a real one.
`README.md`, `docs/CONTRACT.md:62`
