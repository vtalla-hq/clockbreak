"""Write docs/RESULTS_MODELS.md from finished MLflow runs. No number in that file is typed by hand.

python -m baselines.report
"""

import json
import platform
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from importlib.metadata import version

import numpy as np
import pandas as pd

from clockbreak import metrics, predictions
from clockbreak.data import load_demand
from clockbreak.evaluate import ROOT, get_period

from .run_models import NOVEMBERS, REGION_NAMES, SEEDS, SPECS, defaults, find_runs, jobs, key

LABEL = {"BC": "BC", "AB": "Alberta", "ON_EX_NW": "Ontario without NW"}
BASELINES = [("same-hour-yesterday", "clock"), ("same-hour-last-week", "clock")]
INPUTS = {"clock": "clock", "clock_sun": "clock + sun + UTC"}
START_MARK, END_MARK = "<!-- models:start -->", "<!-- models:end -->"


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def title(who):
    model, feature_set = who
    if model.startswith("same-hour") or model.endswith("history-only"):
        return model, "past demand only"
    return model, INPUTS[feature_set]


def spread(values):
    """Mean over seeds, with the lowest and highest seed when there are several."""
    text = f"{np.mean(values):.2f}"
    return text if len(values) == 1 else f"{text} ({min(values):.2f} to {max(values):.2f})"


def gpu():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True
        )
        return out.stdout.strip() or "no GPU"
    except FileNotFoundError:
        return "no GPU"


def main():
    data = load_demand()
    finals, grid = find_runs(data.version, "final"), find_runs(data.version, "grid")
    if any(r.data.tags["unsealed"] != "False" for r in finals + grid):
        raise SystemExit("a run used unsealed data; this report must not include it")
    runs = defaultdict(dict)  # (model, inputs) -> period -> seed -> run
    for r in reversed(finals):  # newest wins
        p = r.data.params
        if key(r)[-1] != defaults(p["model"]):
            continue  # made with settings that were later replaced
        runs[p["model"], p["feature_set"]].setdefault(p["period"], {})[int(p["seed"])] = r
    order = list(dict.fromkeys((m, fs) for name in SPECS for m, fs, *_ in jobs("final", name)))
    missing = sorted(
        f"{m} {fs} seed {s} {p}" for name in SPECS for m, fs, s, p, _ in jobs("final", name)
        if s not in runs[m, fs].get(p, {})
    )  # fmt: skip
    shown = [w for w in order if "tune" in runs[w]]

    def value(who, period, metric):
        return [r.data.metrics[metric] for _, r in sorted(runs[who][period].items())]

    draws_cache = {}

    def draws(who, period, region):
        """Bootstrap means averaged over seeds; the same resampled days for every model."""
        if (who, period) not in draws_cache:
            p = get_period(period, data)
            days, total = pd.date_range(p.first_day, p.last_day), defaultdict(list)
            for r in runs[who][period].values():
                file = ROOT / "data" / "predictions" / f"{r.info.run_id}.parquet"
                for name, s in metrics.score_rows(predictions.read(file), data).groupby("region"):
                    total[name].append(metrics.bootstrap_means(s, days))
            draws_cache[who, period] = {name: np.mean(v, axis=0) for name, v in total.items()}
        return draws_cache[who, period][region]

    def difference(a, b, period, region):
        """a minus b in MAPE points; below zero means a has the smaller error."""
        gap = np.mean(value(a, period, f"{region}.mape")) - np.mean(value(b, period, f"{region}.mape"))
        lo, hi = metrics.interval(draws(a, period, region) - draws(b, period, region))
        return gap, lo, hi

    def show(d):
        return f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]"

    dates = sorted(datetime.fromtimestamp(r.info.start_time / 1000, UTC) for r in finals + grid)
    commits = sorted({r.data.tags["git_commit"][:7] for r in finals + grid})
    packages = ", ".join(f"{p} {version(p)}" for p in ("lightgbm", "torch", "chronos-forecasting"))
    head = ["Model", "Inputs"]
    out = [
        "# Trained and pretrained models: results\n",
        "Written by `python -m baselines.report`. Don't edit by hand.\n",
        "```\n# without a GPU: uv sync --locked --group baselines",
        "uv sync --locked --no-group cpu --extra cuda --group baselines",
        "# then, with CLOCKBREAK_STAGED_DIR set, for each model:",
        "uv run --no-sync python -m baselines.run_models grid --model lightgbm      # and transformer, scratch-net",
        "uv run --no-sync python -m baselines.run_models final --model lightgbm     # and every other model:",
        f"# {', '.join(m for m in SPECS if m != 'lightgbm')}",
        "uv run --no-sync python -m baselines.report\n```\n",
        f"Machine: {platform.system()} {platform.release()}, {platform.processor()}, {gpu()}. {packages}. ",
        f"Runs: {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d} UTC, from commits {', '.join(commits)}. "
        f"Real data, `data_version` {data.version}, weather `none`. "
        "Every run used sealed data: demand from 1 November 2026 on was dropped on loading.\n",
        "MAPE is in percent and lower is better. LightGBM and scratch-net (the temporal CNN in `src/model`) have "
        f"{len(SEEDS)} seeds everywhere; the Transformer has {len(SEEDS)} on the tune period and the two newest "
        "Novembers and one elsewhere. Scores are means over seeds, with the lowest and highest seed in brackets. "
        "Square brackets are 95% block-bootstrap "
        "ranges (7-day blocks), which cover the choice of days, not of seeds. Regions have different data delays, so "
        "don't compare error levels between them.\n",
    ]  # fmt: skip
    if missing:
        out.append(f"**Not finished: {len(missing)} planned runs.** " + "; ".join(missing) + ".\n")

    out.append("## January to October 2026 (the tune period)\n")
    out.append(
        "Trained through 2025. LightGBM, Transformer and scratch-net settings were picked on these same days, so "
        "their scores here are flattering.\n"
    )
    rows = [[*title(w), *(spread(value(w, "tune", f"{r}.mape")) for r in REGION_NAMES)] for w in shown]
    out.append(table(head + [LABEL[r] for r in REGION_NAMES], rows))
    out.append("Difference from each simple baseline, in MAPE points. Below zero: the model has the smaller error.\n")
    rows = [
        [*title(w), b[0], *(show(difference(w, b, "tune", r)) for r in REGION_NAMES)]
        for w in shown if w not in BASELINES for b in BASELINES
    ]  # fmt: skip
    out.append(table([*head, "Against", *(LABEL[r] for r in REGION_NAMES)], rows))

    out.append("## Past Novembers\n")
    out.append(
        "28 days each side of the clock change. Each year's model was retrained on 2007 to the year before, with "
        "January to early October of that year used only to decide when to stop training. The settings themselves come "
        "from 2026, so these are not a fully blind test. Every region changed its clocks in all these years.\n"
    )
    for r in REGION_NAMES:
        out.append(f"### {LABEL[r]}\n")
        rows = []
        for w in shown:
            cells = [f"{np.mean(value(w, n, f'{r}.mape')):.2f}" if n in runs[w] else "-" for n in NOVEMBERS]
            have = [np.mean(value(w, n, f"{r}.mape")) for n in NOVEMBERS if n in runs[w]]
            rows.append([*title(w), *cells, f"{np.mean(have):.2f}" if len(have) == len(NOVEMBERS) else "-"])
        out.append(table([*head, *(n[-4:] for n in NOVEMBERS), "Mean"], rows))

    out.append("### Losses to a simple baseline\n")
    out.append("Every region and period where a model's mean error was at or above that of either simple baseline.\n")
    losses, compared = [], 0
    for w in shown:
        for period in ("tune", *NOVEMBERS):
            for r in REGION_NAMES:
                for b in BASELINES:
                    if w in BASELINES or period not in runs[w] or period not in runs[b]:
                        continue
                    compared += 1
                    d = difference(w, b, period, r)
                    if d[0] >= 0:
                        losses.append([*title(w), period, LABEL[r], b[0], show(d)])
    out.append(f"{len(losses)} of {compared} comparisons.\n")
    if losses:
        out.append(table([*head, "Period", "Region", "Lost to", "Difference"], losses))

    out.append("## Clock only against clock + sun + UTC\n")
    out.append(
        "Error with sun and UTC minus error with the clock only, in MAPE points. Below zero: the extra inputs went "
        "with a smaller error. `Seed gap` is the largest difference between two seeds of the same model on the tune "
        "period; a difference smaller than that is not a finding.\n"
    )
    rows = []
    for model in dict.fromkeys(m for m, fs in shown if fs == "clock_sun"):
        a, b = (model, "clock_sun"), (model, "clock")
        for r in REGION_NAMES:
            both = [n for n in NOVEMBERS if n in runs[a] and n in runs[b]]
            gaps = [difference(a, b, n, r)[0] for n in both]
            seeds = [np.ptp(value(w, "tune", f"{r}.mape")) for w in (a, b)]
            seed_gap = f"{max(seeds):.2f}" if len(runs[a]["tune"]) > 1 else "no training"
            better = f"{sum(g < 0 for g in gaps)} of {len(gaps)}"
            nov = f"{np.mean(gaps):+.2f} ({min(gaps):+.2f} to {max(gaps):+.2f})" if gaps else "-"
            rows.append([model, LABEL[r], show(difference(a, b, "tune", r)), seed_gap, nov, better])
    columns = ["Model", "Region", "Tune period", "Seed gap", "Novembers: mean (range)", "Novembers with smaller error"]
    out.append(table(columns, rows))

    out.append("## Error change around the clock change, in normal years\n")
    out.append(
        "`jump_minus_ontario`: how much more a region's MAPE rose after the change than Ontario's did, in points. "
        "Nothing unusual happened to the clocks in these years, so this is the spread that November 2026 has to be "
        "compared with. Lowest, mean and highest November.\n"
    )
    rows = []
    for w in shown:
        cells = []
        for r in ("BC", "AB"):
            v = [np.mean(value(w, n, f"{r}.jump_minus_ontario")) for n in NOVEMBERS if n in runs[w]]
            cells.append(f"{min(v):+.2f} / {np.mean(v):+.2f} / {max(v):+.2f}" if v else "-")
        rows.append([*title(w), *cells])
    out.append(table([*head, "BC", "Alberta"], rows))

    out.append("## How settings were chosen\n")
    out.append(
        "Tune period, seed 0, mean MAPE over the three regions. The cheapest setting within 0.01 points of the best "
        "mean is used everywhere, for both input sets; that tolerance was set after seeing LightGBM's rows, which "
        "barely differ. The first grid runs started before their code was committed. The Transformer's grid ran on "
        "PyTorch's slower attention code; later fits use the faster one, which rounds differently. Its seed 0 scores "
        "on the tune period reuse the grid's fit. scratch-net's grid was committed before any of its runs. Its layers "
        "and loss were picked before that, by training through 2024 and comparing errors on all of 2025, so its "
        "November 2025 score isn't fully blind either.\n"
    )
    chosen = defaultdict(dict)
    for r in reversed(grid):
        p = r.data.params
        score = np.mean([r.data.metrics[f"{x}.mape"] for x in REGION_NAMES])
        chosen[p["model"], json.dumps(json.loads(p["settings"]), sort_keys=True)][p["feature_set"]] = score
    rows = []
    for (model, settings), s in sorted(chosen.items(), key=lambda kv: (kv[0][0], np.mean(list(kv[1].values())))):
        used = "yes" if settings == defaults(model) else ""
        both = f"{np.mean(list(s.values())):.3f}" if len(s) == 2 else "-"
        rows.append([model, f"`{settings}`", *(f"{s[f]:.3f}" if f in s else "-" for f in INPUTS), both, used])
    out.append(table(["Model", "Settings", *INPUTS.values(), "Mean", "Used"], rows))

    out.append("## Limits\n")
    out.append(
        "- Chronos-3-mini is `amazon/chronos-3-mini`, Apache-2.0, at a pinned revision, with no training here. Its "
        "card gives a training cutoff of 15 January 2025, and its data list includes electricity series. Whether it "
        "saw this demand isn't stated, so Novembers before 2025 aren't a clean test for it.\n"
        "- Its sun and clock inputs are missing for the hours between the last published demand and midnight, "
        "because the shared windows don't offer them. That may hold those two rows back.\n"
        "- All models see 14 days of demand history at most. No weather is used.\n"
        "- History holds final figures, not the first versions a live forecast would get.\n"
        "- November 2026 is left out of this page. It is judged by its own rules in [RESULTS_2026.md](RESULTS_2026.md).\n"
    )
    out.append("## MLflow runs\n")
    out.append("Seeds in order 0, 1, 2. Runs are stored locally and aren't in git.\n")
    rows = [
        [*title(w), period, " ".join(r.info.run_id for _, r in sorted(runs[w][period].items()))]
        for w in shown for period in ("tune", *NOVEMBERS) if period in runs[w]
    ]  # fmt: skip
    out.append(table([*head, "Period", "Runs"], rows))
    path = ROOT / "docs" / "RESULTS_MODELS.md"
    path.write_text("\n".join(out), encoding="utf-8", newline="\n")

    # The short version, between markers in the shared results file. Everything outside them belongs to others.
    rows = [
        [*title(w), *(f"{np.mean(value(w, p, f'{r}.mape')):.2f}" for p in ("tune", "nov-2025") for r in REGION_NAMES)]
        for w in shown if "nov-2025" in runs[w]
    ]  # fmt: skip
    block = [
        START_MARK,
        "## Trained and pretrained models\n",
        f"Real data (`data_version` {data.version}), no weather. Run {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d} UTC "
        f"on {platform.system()} {platform.release()}, {gpu()}, from commits {', '.join(commits)}. Written by "
        "`python -m baselines.report`; the run commands, ranges, seeds, all ten past Novembers, losses, limits and "
        "MLflow runs are in [RESULTS_MODELS.md](RESULTS_MODELS.md).\n",
        "MAPE in percent, mean over seeds. Settings were picked on the 2026 period, so those three columns are "
        "flattering for LightGBM, the Transformer and scratch-net.\n",
        table([*head, *(f"{n}: {LABEL[r]}" for n in ("Jan-Oct 2026", "Nov 2025") for r in REGION_NAMES)], rows),
        f"Losses to a simple baseline: {len(losses)} of {compared} comparisons.\n",
        *([f"**Not finished: {len(missing)} planned runs.**\n"] if missing else []),
        END_MARK,
    ]
    shared = ROOT / "docs" / "RESULTS.md"
    text = shared.read_text(encoding="utf-8")
    if START_MARK in text:
        before, _, rest = text.partition(START_MARK)
        text = before + "\n".join(block) + rest.partition(END_MARK)[2]
        shared.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {path}; {len(missing)} planned runs missing")


if __name__ == "__main__":
    main()
