#!/usr/bin/env bash
# Run every day between 01:00 and 04:00 UTC on the machine that holds Project A's staged data, after its download
# and parse. Before 01:00 BC's inputs aren't final; from 04:00 (05:00 in winter) Ontario's day has begun.
set -euo pipefail
cd "$(dirname "$0")/.."
. infra/live.env
if [ "$CLOCKBREAK_UNSEAL" != yes ]; then
  echo "sealed: no live forecast until the owner sets CLOCKBREAK_UNSEAL=yes in infra/live.env"
  exit 0
fi
record=${CLOCKBREAK_RECORD_DIR:-data/record}
publish() { # never forced, so a rewritten history is refused
  if git -C "$record" remote get-url origin >/dev/null 2>&1; then git -C "$record" push -q origin live-record; fi
}
failed=0
uv run --no-sync python -m api.daily forecast --record "$record" --unseal || failed=1
publish || failed=1 # before scoring: a slow score must not delay the proof
uv run --no-sync python -m api.daily score --record "$record" --unseal || failed=1
publish || failed=1
exit $failed
