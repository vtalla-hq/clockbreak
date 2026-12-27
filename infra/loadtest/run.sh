#!/usr/bin/env bash
# Measure the service on this machine and write infra/loadtest/RESULTS.md. SYNTHETIC record, needs Docker and Python 3.
#   flock /tmp/heavy.lock bash infra/loadtest/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export CLOCKBREAK_LISTEN=127.0.0.1:8017
compose() { docker compose -p clockbreak-load -f infra/compose.yaml --profile demo "$@"; }
out=$(mktemp -d)
trap 'compose logs --tail 5 api; compose down --volumes; rm -rf "$out"' EXIT
compose build --quiet
compose up --detach --wait api
for rate in ${RATES:-50 100 200 400}; do
  docker run --rm --network clockbreak-load_default --cpus 2 --memory 768m -e "RATE=$rate" \
    -v "$PWD/infra/loadtest/load.js:/load.js:ro" grafana/k6:2.4.0 run --quiet --no-usage-report /load.js \
    2>"$out/$rate.err" | grep '^RESULT ' >> "$out/results.txt" || { tail -5 "$out/$rate.err"; exit 1; }
done
compose exec -T api cat /sys/fs/cgroup/memory.peak > "$out/peak"
python3 infra/loadtest/report.py "$out/results.txt" "$out/peak" > "$out/RESULTS.md"
cp "$out/RESULTS.md" infra/loadtest/RESULTS.md
cat infra/loadtest/RESULTS.md
