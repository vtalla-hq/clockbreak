"""Run every model through the scoring harness, skipping runs MLflow already has.

    python -m baselines.run_models grid  --model lightgbm        # settings, scored on January to October 2026
    python -m baselines.run_models final --model lightgbm        # chosen settings: tune period and past Novembers

Needs CLOCKBREAK_STAGED_DIR. Safe to stop and start again: finished runs are skipped, unfinished fits resume from
data/checkpoints. It can't unseal anything.
"""

import argparse
import json
import time
from itertools import product

import mlflow

from clockbreak.data import load_demand
from clockbreak.evaluate import ROOT, evaluate, load_model

SPECS = {
    "same-hour-yesterday": "baselines.naive:SameHourYesterday",
    "same-hour-last-week": "baselines.naive:SameHourLastWeek",
    "lightgbm": "baselines.gbm:LightGBMForecaster",
    "transformer": "transformer.forecaster:TransformerForecaster",
    "chronos-3-mini": "baselines.pretrained:ChronosZeroShot",
    "chronos-3-mini-history-only": "baselines.pretrained:ChronosHistoryOnly",
}
TRAINED = ("lightgbm", "transformer")
SEEDS = (0, 1, 2)
NOVEMBERS = tuple(f"nov-{y}" for y in range(2016, 2026))
# Each entry changes the module's DEFAULTS. Picked by the mean error over regions and both feature sets, seed 0.
GRID = {
    "lightgbm": [
        {},
        {"num_leaves": 31},
        {"num_leaves": 127},
        {"min_data_in_leaf": 400},
        {"learning_rate": 0.025},
    ],
    "transformer": [{}, {"width": 64, "layers": 2}, {"lr": 3e-4}, {"dropout": 0.0}, {"epochs": 24}],
}
REGION_NAMES = ("BC", "AB", "ON_EX_NW")


def find_runs(data_version: str, purpose: str | None = None):
    """Finished runs of this module on this data, newest first."""
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name("clockbreak") is None:
        return []
    query = f"attributes.status = 'FINISHED' and tags.data_version = '{data_version}'"
    query += f" and tags.purpose = '{purpose}'" if purpose else " and tags.purpose LIKE '%'"
    return mlflow.search_runs(
        experiment_names=["clockbreak"], filter_string=query, output_format="list", max_results=5000
    )


def key(run):
    p = run.data.params
    return p["model"], p["feature_set"], int(p["seed"]), p["period"], run.data.tags["settings_changed"]


def jobs(stage: str, model: str):
    trained = model in TRAINED
    sets = ("clock",) if model.startswith("same-hour") or model.endswith("history-only") else ("clock", "clock_sun")
    if stage == "grid":
        return [(model, fs, 0, "tune", json.dumps(g, sort_keys=True)) for g, fs in product(GRID[model], sets)]
    # Seed 0 of everything comes before seed 1 of anything, so a stopped session still leaves a full table.
    seeds = SEEDS if trained else (0,)
    every = product(seeds, ("tune", *NOVEMBERS), sets)
    # A Transformer fit takes minutes, so its extra seeds cover only the tune period and the two newest Novembers.
    few = ("tune", *NOVEMBERS[-2:])
    return [(model, fs, s, p, "{}") for s, p, fs in every if s == 0 or model != "transformer" or p in few]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["grid", "final"])
    p.add_argument("--model", choices=list(SPECS), required=True)
    p.add_argument("--minutes", type=float, default=float("inf"), help="start no new run after this long")
    a = p.parse_args(argv)
    started = time.monotonic()
    data = load_demand()
    done = {key(r) for r in find_runs(data.version, a.stage)}
    todo = [j for j in jobs(a.stage, a.model) if j not in done]
    print(f"{len(todo)} runs to do", flush=True)
    for name, feature_set, seed, period, changed in todo:
        if time.monotonic() - started > 60 * a.minutes:
            break
        began = time.monotonic()
        extra = {"checkpoint_dir": ROOT / "data" / "checkpoints", **json.loads(changed)} if name in TRAINED else {}
        model = load_model(SPECS[name], feature_set=feature_set, seed=seed, **extra)
        run_id, result = evaluate(model, data, period)
        client = mlflow.MlflowClient()
        client.set_tag(run_id, "settings_changed", changed)
        client.set_tag(run_id, "purpose", a.stage)
        scores = " ".join(f"{r} {result[f'{r}.mape']:.2f}" for r in REGION_NAMES)
        print(f"{name} {feature_set} seed {seed} {period} {changed}: {scores} | {run_id}", end=" ")
        print(f"{time.monotonic() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
