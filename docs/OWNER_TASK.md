# Walkthrough: the PyTorch model

This was the owner's guide for writing `src/model/`. Claude Code agents wrote it instead, so this page now explains the finished
code. Line numbers were checked on 29 December 2026; if the code moved, search for the function name.

**The problem:** given 14 days of past demand and what's known about tomorrow (clock, holidays, maybe the sun),
predict tomorrow's 24 hourly values, for BC, Alberta and Ontario with one network.

Look at one window first:

```python
from clockbreak.synthetic import write_synthetic
from clockbreak.data import load_demand
from clockbreak.windows import build_windows

data = load_demand(write_synthetic("data/synthetic"))
w = build_windows(data, "2025-06-01", "2025-06-10")
mw, x = w.history(0)
print(w.rows.iloc[0], mw.shape, x.shape, w.future_x(0).shape, w.target(0), w.feature_names)
```

## 1. Numbers a network can learn from: `src/model/dataset.py`
- **Scale.** Demand is near 10,000, and networks train badly on inputs that big. Each region's mean is taken off and the
  result divided by its standard deviation. Both come from training windows only (`forecaster.py:28`).
- **Gaps.** Ontario has 36 missing hours since 2007, and one NaN would turn every weight into NaN. A missing hour gets the mean of the
  same place in that window's other 13 days (`dataset.py:10`). It never looks outside its own window, where unpublished demand might be.
- **Items.** One item holds `history` (336 hours × demand and 11 features), `future` (24 × 11) and `target` (24).
  The features are the hour, weekday and day of year as sine and cosine, weekend, holiday, and the region.

## 2. The network: `src/model/network.py`
A temporal CNN with 135,617 weights, chosen because it reads all 336 hours at once. An LSTM has to step through them.

1. The last week's mean is taken off demand and added back to the answer (`network.py:36`). Demand grew for 19 years, so the network
   learns the distance from last week, not the level.
2. Eight convolution layers look at 3 hours each, spaced 1, 2, 4, ... 128 hours apart. Together the last one sees
   1 + 2 × 255 = 511 hours back, more than the 336 there are (`network.py:13`). Padding goes on the left only, so no hour sees a later one.
3. The last hour's 64 numbers sum up the past. They are joined with each future hour's features, and a small network turns that
   into one forecast.

**Which input tells it that a clock change fell inside the 14 days?** The clock features of every past hour. Position in the history
doesn't fix the hour of the day; the features do.

## 3. The training loop: `src/model/train.py`
- For each batch: forward, loss, `zero_grad`, `backward`, `step` (`train.py:24`).
- **The loss** is absolute error, like the scores, but squared for small misses. Plain absolute error has the same slope however
  small the miss, so training kept jumping around the answer and failed the overfitting test.
- The learning rate falls by the same factor every epoch. After each epoch the network is scored on held-out days, and the weights
  from the best epoch are kept.

## 4. Stop and resume
After every epoch the network, optimiser, losses, scores and best weights go into one file (`train.py:42`). It is written beside the old one and then
swapped in, so a stop while writing leaves the last good file. Batch order and dropout come from the seed and the epoch number alone. A
reviewer killed training five times partway and got the same weights, bit for bit, as an unbroken run (on a CPU).

A checkpoint is only used by a run with the same data, settings, seed, inputs and code (`forecaster.py:71`).

## 5. Joining the harness: `src/model/forecaster.py`
`fit` works out the scale and trains. `predict` turns the output back into MW. `save` keeps the settings and the scale
as well as the weights, because `predict` needs all three. `last_layer` and `loss` let the "tune the last layer" repair work.

## 6. How it was scored
```
python -m baselines.run_models grid --model scratch-net     # settings, on January to October 2026
python -m baselines.run_models final --model scratch-net    # three seeds, ten past Novembers
python -m model.export_check                                # ONNX against PyTorch
```
Scores beside every other model: [RESULTS_MODELS.md](RESULTS_MODELS.md).

## Try it yourself
Break one thing, run `uv run pytest tests/test_model_contract.py tests/model`, read which test fails, and put it back.
- `train.py`: delete the line that loads the optimiser.
- `dataset.py`: return `mw` unchanged from `fill_gaps`.
- `train.py`: replace `lr * decay**epoch` with `lr`.

## Questions to be able to answer
1. **Why scale with training data only?** The mean of later days is information from the future. The score would look better than a
   real forecast could be.
2. **What does the optimiser remember?** Adam keeps running averages of each weight's slope and its square. Without them the first
   steps after a restart have the wrong size, and the weights end up different.
3. **Why does a window start at local midnight?** At a fixed UTC hour, position in the window would tell a clock-only model the UTC time, and
   the comparison between the two input sets would be spoiled.
4. **How does the leak check work, and what would it miss?** It spoils demand that wasn't published yet and forecasts again. It tries only a
   few windows, and it can't see a leak in training, such as a scale worked out from later days. A separate test covers that.
5. **Why is overfitting one batch a good sign, and the training set a bad one?** Eight days memorised shows the parts are
   connected properly. Memorising everything means it learned the past's accidents, and new days get worse.
