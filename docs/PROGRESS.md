# Progress

For whoever continues this work. Trust only what you re-run. Rules: `~/portfolio/MASTER2.md` and `AGENT_RULES.md`.

| Step | State |
|---|---|
| D1a: code in `src/model/`, tests, settings grid on January to October 2026, settings and seeds committed | Done. Settings fixed in a3eadf7: 20 epochs, seeds 0, 1, 2 |
| D1b: review by a new Opus agent, second look by Neon | Opus: no leaks, resume holds, eight findings, all fixed. Neon: maths, signs, days, seal and clock rules match; five smaller findings, all fixed |
| D1c: three seeds on ten past Novembers, report regenerated | Done: 66 final runs, 0 missing; no loss to a simple baseline in 594 comparisons |
| D2: rules in `docs/decisions/06`, code in `src/adapt/real_change.py` | Opened 29 December 2026, once. BC +0.49, Alberta -0.74 beyond Ontario, both within ten ordinary Novembers; no repair stands out. Results in `docs/RESULTS_2026.md` and `web/src/real-change.json`. Recalculated by a new Opus agent with its own code: every number matches; four wording findings, fixed. |
| Site: real results in place of invented charts | Done. Built by Neon, reviewed by a new Opus agent: every drawn mark was right, but the tests would have missed swapped regions. 14 of 16 findings fixed. Left as they are: Ontario's ordinary dots overlap at zero (all are 0.00 by definition), and the GitHub link works for outsiders once the repo is public |
| P1: data-terms scan, secrets scan, fresh clone, README, DEFEND, OWNER_TASK as a walkthrough | Done on 29 December 2026, see below. Visibility, licence and publishing are the coordinator's |

## Facts to keep
- `.venv` is the CPU environment with every group. `.venv-gpu` has CUDA, baselines and export:
  `UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --no-group cpu --extra cuda --group baselines --group export`.
  Call `.venv-gpu/Scripts/python.exe` directly: a plain `uv run` puts the CPU build back.
- `CLOCKBREAK_STAGED_DIR=../last-clock-change/data/staged`, sealed `data_version` 5eb222bd8b34.
- November 2026 was opened on 29 December 2026 for `run_models change`, the 2026 repairs and `adapt.real_change` only. Everything else stays sealed.
- One training job at a time, through `bash ~/portfolio/slot.sh`. `baselines.run_models` skips finished runs and resumes fits.

## Release check (P1), 29 December 2026
- **Fresh clone** of 1e5a184 on Windows, CPU: 151 tests passed, 2 skipped (both need a GPU), ruff clean, the README's command works, 44 page
  tests passed. On the GPU those two pass as well. The page then changed in 986ce3f: 60 page tests passed.
- **Secrets:** gitleaks over the full history (59 commits), none. **Personal data:** no email address, home folder or key in any commit; every
  author and committer address is GitHub's no-reply one.
- **Live site** after 986ce3f: byte for byte the local demo build. Demand on it is all labelled synthetic; the real results on it are error
  figures, the largest 5.87.
- **Not done:** no licence file, no live forecasts, no check on real phones, in Safari or in Firefox, or with a screen reader.

## Data-terms scan (P1), 28 December 2026, new commits checked again on the 29th
Every blob in every commit, the live site, CI artifacts and releases were checked.
- **Raw or hourly operator data: none.** No data file was ever committed; the largest blob is `uv.lock`.
- `web/demo/api/*` (commit 7dea5dd), also what the site serves: invented demand. Rebuilding it with `clockbreak.synthetic` gives the same
  version, ed0192861fcf, and all 72 hourly values to 0.05 MW. The files on the site are byte for byte those in git.
- `docs/PRIOR_ART.md` line 157, from commit bd4092f: two real IESO figures, one hour of Ontario and Northwest demand, quoted with a link.
  Now a percentage in the current file; the two numbers stay in history. IESO's terms allow limited use with a notice.
- **A risk that is off today:** if the owner starts the live job and gives its record a GitHub remote, it would push hourly real demand
  (`y_mw` in each score file, `api/daily.py`) and last-week or latest-day demand copied as a forecast. `api/README.md` now warns first.
- `docs/RESULTS*.md` and the site hold average errors worked out from operator data, not demand.
- CI artifacts: seven gitleaks reports, no data. No releases, no other branches.

## Web design upgrade, 30 December 2026
- **Commit:** `23e99c8` (`web/index.html`, `web/src/App.tsx`, `web/src/charts.tsx`, `web/src/observatory.tsx`, `web/src/style.css`, `web/e2e/page.spec.ts`).
- **Changes:** Upgraded the site to a Daylight Power Grid Dispatch & ML Regime-Shift Observatory palette (`#F4F7FA` / `#FFFFFF` / `#EBF0F6`, Solar-Gold / Grid-Cobalt / Signal-Teal), added the interactive Solar vs. Wall-Clock 60-Min Phase Visualizer, the interactive Model & Feature-Set Inspector with before→after MAPE delta bars, and the verified 5-item ML Engineering & Validation Spec Strip while keeping all real November 2026 tables, mark geometry, and demo disclosures intact.
- **Verification:** `npm run build` (164 ms), `npm run build:demo` (181 ms), `npm test` (64 passed in 23.6 s across phone/desktop light/dark including axe-core, mark-position, overflow, reduced-motion, and copy rules). Visually inspected `1440px` and `390px` Chromium screenshots with zero overflow or label overlap.
