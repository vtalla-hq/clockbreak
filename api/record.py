"""The live record: a git repository where forecasts and scores are added once and never changed.

    forecasts/2026-12-27.parquet     clockbreak.predictions format, one local day, every region
    scores/2026-12-27/BC.json        that day scored against real demand, once it was published
    comparisons/nov-2025.json        a before/after backtest; may be replaced, isn't part of the live record

`python -m api.record DIR` checks it. Two separate clocks must say a forecast came first: created_at inside the
file and the time of the git commit that added it. Both come from the computer that ran the job, so what makes them
hard to fake is a copy on a server someone else runs: see .github/workflows/witness.yml.
"""

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from clockbreak import predictions

APPEND_ONLY = ("forecasts", "scores")


def now() -> pd.Timestamp:
    """The only clock the job uses. Tests and the synthetic demo replace it."""
    return pd.Timestamp.now("UTC")


def git(record: Path, *args, **env) -> str:
    base = ["git", "--no-optional-locks", "-c", "core.autocrlf=false", "-c", "core.quotepath=false"]
    # The container reads a record owned by another user.
    done = subprocess.run(
        [*base, "-c", "safe.directory=*", *args],
        cwd=record, capture_output=True, text=True, encoding="utf-8", env={**os.environ, **env},
    )  # fmt: skip
    if done.returncode:
        raise RuntimeError(f"git {args[0]} failed in {record}: {done.stderr.strip()}")
    return done.stdout


def open_record(record: Path) -> Path:
    """Create an empty record if there is none yet."""
    record = Path(record)
    record.mkdir(parents=True, exist_ok=True)
    if not (record / ".git").exists():
        if any(record.iterdir()):
            raise RuntimeError(f"{record} has files but is not a git repository")
        git(record, "init", "-q", "-b", "live-record")
    return record


def _changes(record: Path) -> dict[str, list[tuple[str, str, pd.Timestamp]]]:
    """path -> [(A, M or D, commit, commit time), ...], oldest first."""
    if not git(record, "for-each-ref", "--count=1"):
        return {}  # no commits yet
    log = git(
        record, "log", "--reverse", "-m", "--full-history", "--no-renames", "--name-status", "--format=\x01%H %ct",
        "--", *APPEND_ONLY,
    )  # fmt: skip
    out: dict[str, list] = {}
    for line in log.splitlines():
        if line.startswith("\x01"):
            commit, seconds = line[1:].split()
            when = pd.Timestamp(int(seconds), unit="s", tz="UTC")
        elif line:
            status, path = line.split("\t")
            out.setdefault(path, []).append((status, commit, when))
    return out


def add(record: Path, files: dict[str, bytes], message: str, replace: bool = False) -> str:
    """Write and commit files. Refuses any path that exists now or ever did, unless `replace`."""
    if not replace:
        seen = _changes(record)
        for path in files:
            if path in seen or (record / path).exists():
                raise FileExistsError(f"{path} is already in the record; it is never overwritten")
    written = []
    try:
        for path, content in files.items():
            target = record / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "wb" if replace else "xb") as f:
                written.append(target)
                f.write(content)
        git(record, "add", "--", *files)
        stamp = f"{int(now().timestamp())} +0000"  # set here so a date left in the environment can't leak in
        git(
            record, "commit", "-q", "--no-verify", "-m", message, "--", *files,
            GIT_AUTHOR_DATE=stamp, GIT_COMMITTER_DATE=stamp,
        )  # fmt: skip
    except Exception:
        if not replace:  # leave nothing half-added, or the next run would refuse
            subprocess.run(["git", "rm", "-q", "--cached", "--ignore-unmatch", "--", *files], cwd=record, check=False)
            for target in written:
                target.unlink(missing_ok=True)
        raise
    return git(record, "rev-parse", "HEAD").strip()


@dataclass(frozen=True)
class Proof:
    commit: str | None
    committed_at: pd.Timestamp | None
    problem: str | None  # None means it counts


def _forecast_problem(path: Path, committed_at: pd.Timestamp) -> str | None:
    df = predictions.read(path)
    if {str(d.date()) for d in df["window_date"].unique()} != {path.stem}:
        return "the file holds another day than its name says"
    if not predictions.published_ahead(df).all():
        return "created after its day had started"
    if committed_at >= df["target_start_utc"].min():
        return "committed after its day had started"
    if df["created_at"].max() > committed_at + pd.Timedelta(seconds=1):  # git keeps whole seconds
        return "created_at is later than the commit that added it"
    return None


def verify(record: Path) -> dict[str, Proof]:
    """Every forecast and score file the record holds or ever held, with the reason if it doesn't count."""
    record = Path(record)
    changes = _changes(record)
    on_disk = {p.relative_to(record).as_posix() for top in APPEND_ONLY for p in (record / top).rglob("*.*")}
    dirty = {line[3:] for line in git(record, "status", "--porcelain", "-uall", "--no-renames").splitlines()}
    out = {}
    for path in sorted(on_disk | changes.keys()):
        history = changes.get(path)
        if not history:
            out[path] = Proof(None, None, "never committed")
            continue
        _, commit, when = history[0]
        problem = None
        if len(history) > 1:
            problem = "changed or deleted after it was added"
        elif path in dirty:
            problem = "the copy on disk differs from the committed one"
        elif path.startswith("forecasts/"):
            try:
                problem = _forecast_problem(record / path, when)
            except (ValueError, KeyError, OSError) as e:
                problem = f"unreadable: {e}"
        out[path] = Proof(commit, when, problem)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("record", type=Path)
    p.add_argument("--expect-next-day", action="store_true", help="fail unless the coming day is already committed")
    a = p.parse_args(argv)
    proofs = verify(a.record)
    for path, proof in proofs.items():
        print(f"{'FAIL' if proof.problem else 'ok  '} {path} {proof.committed_at} {proof.problem or ''}".rstrip())
    bad = sum(proof.problem is not None for proof in proofs.values())
    print(f"{len(proofs) - bad} good, {bad} bad, checked at {now():%Y-%m-%d %H:%M:%S} UTC")
    if a.expect_next_day:
        day = now().tz_convert("America/Toronto").date() + pd.Timedelta(days=1)
        proof = proofs.get(f"forecasts/{day}.parquet")
        if proof is None or proof.problem:
            print(f"FAIL no valid forecast for {day} yet")
            return 1
        print(f"ok   the forecast for {day} was here before that day began")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
