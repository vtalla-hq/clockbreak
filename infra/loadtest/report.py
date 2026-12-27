"""Turn k6's output into RESULTS.md. Called by run.sh; every number here was measured in that run."""

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def main(results: str, peak: str) -> None:
    cpu = next(line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"""# Load test

Written by `flock /tmp/heavy.lock bash infra/loadtest/run.sh`
on {datetime.now(UTC):%Y-%m-%d %H:%M} UTC, commit {commit}.
Machine: {cpu.split(":")[1].strip()}, {platform.system()} {platform.release()}, shared with other work.
Service: one container limited to 1 CPU and 512 MB, SYNTHETIC record. k6 ran beside it, so no network is included.
Each row: 20 seconds at a fixed rate, split evenly over the page and the three API calls it makes.

| Asked for (requests/s) | Answered (requests/s) | Median (ms) | p95 (ms) | p99 (ms) | Failed | Never sent |
|---|---|---|---|---|---|---|""")
    for line in Path(results).read_text().splitlines():
        r = json.loads(line.removeprefix("RESULT "))
        m = {name: metric["values"] for name, metric in r["metrics"].items()}
        t = m["http_req_duration"]
        dropped = int(m.get("dropped_iterations", {}).get("count", 0))
        print(
            f"| {r['rate']} | {m['http_reqs']['rate']:.0f} | {t['med']:.1f} | {t['p(95)']:.1f} | {t['p(99)']:.1f} "
            f"| {100 * m['http_req_failed']['rate']:.2f}% | {dropped} |"
        )
    print(f"\nMost memory the service used, all runs: {int(Path(peak).read_text()) / 2**20:.0f} MB.")
    print("\nNever sent: requests k6 couldn't start because 400 earlier ones were still waiting.")


if __name__ == "__main__":
    main(*sys.argv[1:])
