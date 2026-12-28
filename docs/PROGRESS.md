# Progress

For whoever continues this work. Trust only what you re-run. Rules: `~/portfolio/MASTER2.md` and `AGENT_RULES.md`.

| Step | State |
|---|---|
| D1a: code in `src/model/`, tests, settings grid on January to October 2026, settings and seeds committed | In progress (Opus builder) |
| D1b: review by a new Opus agent, second look by Neon | Waiting for D1a |
| D1c: three seeds on ten past Novembers, report regenerated | Waiting for D1b |
| D2: plan committed, then the real November 2026 change scored once, repair chart | Waiting for D1 |
| Site: real results in place of invented charts | Waiting for D2 |
| P1: data-terms scan, secrets scan, fresh clone, README, DEFEND, OWNER_TASK as a walkthrough | In progress |

## Facts to keep
- `.venv` is the CPU environment with every group. `.venv-gpu` has CUDA, baselines and export:
  `UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --no-group cpu --extra cuda --group baselines --group export`.
  Call `.venv-gpu/Scripts/python.exe` directly: a plain `uv run` puts the CPU build back.
- `CLOCKBREAK_STAGED_DIR=../last-clock-change/data/staged`, sealed `data_version` 5eb222bd8b34.
- November 2026 is still sealed in this repo. Nothing has been run with `--unseal` on real data.
- One training job at a time, through `bash ~/portfolio/slot.sh`. `baselines.run_models` skips finished runs and resumes fits.
