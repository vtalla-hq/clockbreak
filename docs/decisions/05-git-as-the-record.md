# 5. Live forecasts are git commits, not database rows

**Problem.** A track record is worth nothing if the forecasts could have been written afterwards.

**Choice.** Each day's forecast is one file added by one commit before the day starts, never changed. A check reads the
history and drops anything that breaks the rule. The service only shows files that pass.

**Rejected: PostgreSQL, which the plan named.** Rows can be edited without a trace, and nothing here needs queries that files
can't answer.

**Cost.** Commit times come from the owner's computer. Outside proof needs the branch pushed to GitHub, where a workflow notes
when it first saw each file.
