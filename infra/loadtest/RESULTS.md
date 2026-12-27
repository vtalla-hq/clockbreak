# Load test

Written by `flock /tmp/heavy.lock bash infra/loadtest/run.sh`
on 2026-12-26 21:36 UTC, commit e705ccb.
Machine: AMD Ryzen 7 5800X 8-Core Processor, Linux 6.18.58.1-microsoft-standard-WSL2, shared with other work.
Service: one container limited to 1 CPU and 512 MB, SYNTHETIC record. k6 ran beside it, so no network is included.
Each row: 20 seconds at a fixed rate, split evenly over the page and the three API calls it makes.

| Asked for (requests/s) | Answered (requests/s) | Median (ms) | p95 (ms) | p99 (ms) | Failed | Never sent |
|---|---|---|---|---|---|---|
| 50 | 50 | 1.7 | 8.5 | 12.1 | 0.00% | 0 |
| 100 | 100 | 1.6 | 569.3 | 1069.6 | 0.00% | 8 |
| 200 | 159 | 1249.4 | 4867.0 | 6120.8 | 0.00% | 655 |
| 400 | 165 | 1539.4 | 4977.8 | 6452.4 | 0.00% | 4518 |

Most memory the service used, all runs: 161 MB.

Never sent: requests k6 couldn't start because 400 earlier ones were still waiting.
