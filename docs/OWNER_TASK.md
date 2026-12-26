# Your task: the PyTorch model and its training loop

You write everything in `src/model/`. The files hold signatures and docstrings only. The tests in
`tests/test_model_contract.py` are skipped; delete an `@owner_builds` line when that part is ready, then run

```
uv run pytest tests/test_model_contract.py -x
```

**The problem:** given 14 days of past demand and what's known about tomorrow (clock, holidays, maybe the sun),
predict tomorrow's 24 hourly values.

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

## Step 1. `dataset.py`: numbers a network can learn from
A `Dataset` needs `__len__` and `__getitem__`; a `DataLoader` then stacks items into batches.

- **Scale demand.** Networks train badly on inputs near 10,000. Subtract the region's mean and divide by its
  standard deviation. *Why must those come from training windows only?*
- **Fill gaps.** Ontario has 36 missing hours since 2007 (May, October and November 2016, May 2025). One NaN turns every weight into NaN. Pick a rule.
- Leave out `target` when targets are hidden, because `predict` uses this class too.

Test: `test_shapes` (also needs step 2).

## Step 2. `network.py`: the model
Pick one and be ready to say why.

- **LSTM:** reads the history hour by hour and carries a memory. Its final memory, joined with each future hour's
  features, feeds a small linear layer. Simple, but slower.
- **Temporal CNN:** stacked 1-D convolutions with growing gaps (dilations). Faster. Work out how many hours back it
  can see; it should cover at least a week.

Get shapes right first: print them after every layer. Note that history position doesn't fix the clock hour when a
clock change falls inside those 14 days. *Which input tells the network?*

## Step 3. `train.py`: the loop
For each batch: forward, loss, `zero_grad`, `backward`, `step`. Average the loss per epoch.

Then `test_can_overfit_one_batch`: the network must memorise eight days. If it can't, there's a bug; more data
won't help. Usual causes: wrong shapes in the loss (check that broadcasting isn't hiding one), a missing
`zero_grad`, or a learning rate that's far off.

## Step 4. Checkpoint and resume
A free GPU session can end at any time. After each epoch save the network, the **optimiser** (Adam keeps running
averages), the losses and the epoch number. `test_resume_equals_never_stopping` compares four epochs straight with
two, a stop, and two more. If only that fails, look at shuffling: the batch order of epoch 3 has to be the same
in both cases. Random state after a restart isn't.

## Step 5. `forecaster.py`: join the harness
- `fit`: work out the scale, build datasets, train. Use `tune` to stop early if you like; it can be None.
- `predict`: `net.eval()`, no gradients, and turn the output back into MW.
- `save` and `load`: weights alone aren't enough. What else does `predict` need?

`test_no_leakage_and_saved_model_matches` changes all demand that wasn't yet published and checks that your forecast
stays the same.

## Step 6. The real run
```
uv run python -m clockbreak.evaluate --model model.forecaster:ScratchForecaster --period tune --feature-set clock
uv run python -m clockbreak.evaluate --model model.forecaster:ScratchForecaster --period tune --feature-set clock_sun
```
Choose settings on `tune`, never on November 2026. Run several seeds: if seeds differ more than the two feature
sets do, there's no difference to report. Compare with both baselines, and keep the result if it loses.

GPU setup is in the README. Move both the network and each batch to the device, and save checkpoints so they load
on a CPU too (`map_location`).

## You should be able to answer
1. Why scale with training data only?
2. What does the optimiser remember, and what breaks if you don't save it?
3. Why does a window start at local midnight and not at a fixed UTC hour?
4. How does the leak check work, and which mistake would it miss?
5. Why is overfitting one batch a good sign and overfitting the training set a bad one?
