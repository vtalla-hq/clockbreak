# Progress

For whoever continues this work. Trust only what you re-run. Rules: `~/portfolio/MASTER2.md` and `AGENT_RULES.md`.

| Step | State |
|---|---|
| D1a: code in `src/model/`, tests, settings grid on January to October 2026, settings and seeds committed | Done. Settings fixed in a3eadf7: 20 epochs, seeds 0, 1, 2 |
| D1b: review by a new Opus agent, second look by Neon | Opus: no leaks, resume holds, eight findings, all fixed. Neon: maths, signs, days, seal and clock rules match; five smaller findings, all fixed. README still to update |
| D1c: three seeds on ten past Novembers, report regenerated | Resumed 29 December, 20 of 60 left: `baselines.run_models final --model scratch-net`, log in `data/final-scratch.log`. Then `python -m baselines.report` |
| D2: rules in `docs/decisions/06`, code in `src/adapt/real_change.py` | Ready. Order: scratch-net repairs on 2016-2025 (`--real-only`), then `run_models change --unseal` for all seven models, repairs for 2026, `adapt.real_change --unseal`. Commands are in the text that file writes |
| Site: real results in place of invented charts | Waiting for D2 |
| P1: data-terms scan, secrets scan, fresh clone, README, DEFEND, OWNER_TASK as a walkthrough | In progress |

## Facts to keep
- `.venv` is the CPU environment with every group. `.venv-gpu` has CUDA, baselines and export:
  `UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --no-group cpu --extra cuda --group baselines --group export`.
  Call `.venv-gpu/Scripts/python.exe` directly: a plain `uv run` puts the CPU build back.
- `CLOCKBREAK_STAGED_DIR=../last-clock-change/data/staged`, sealed `data_version` 5eb222bd8b34.
- November 2026 is still sealed in this repo. Nothing has been run with `--unseal` on real data.
- One training job at a time, through `bash ~/portfolio/slot.sh`. `baselines.run_models` skips finished runs and resumes fits.

## Data-terms scan (P1), 28 December 2026
Every blob in every commit, the live site, CI artifacts and releases were checked.
- **Raw or hourly operator data: none.** No data file was ever committed; the largest blob is `uv.lock`.
- `web/demo/api/*` (commit 7dea5dd), also what the site serves: invented demand. Rebuilding it with `clockbreak.synthetic` gives the same
  version, ed0192861fcf, and all 72 hourly values to 0.05 MW. The files on the site are byte for byte those in git.
- `docs/PRIOR_ART.md` line 157, from commit bd4092f: two real IESO figures, one hour of Ontario and Northwest demand, quoted with a link.
  Now a percentage in the current file; the two numbers stay in history. IESO's terms allow limited use with a notice.
- `docs/RESULTS*.md` and the site hold average errors worked out from operator data, not demand.
- CI artifacts: seven gitleaks reports, no data. No releases, no other branches.
