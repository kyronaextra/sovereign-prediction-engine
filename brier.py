#!/usr/bin/env python3
"""Local, append-only binary forecast scoring. Python 3.10+, stdlib only."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def probability(p):
    if type(p) not in (float, int) or not 0 <= p <= 1:
        raise ValueError("probability must be a finite number in [0, 1]")
    return float(p)


def label(s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError("IDs, estimator names and sources must be nonempty strings")
    return s


@contextmanager
def locked(path):
    """Serialize this CLI's readers/writers; refuse stale locks rather than guess."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.close(fd)
        yield
    finally:
        lock.unlink()


def replay(path):
    forecasts, outcomes = {}, {}
    if not path.exists():
        return forecasts, outcomes
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                if not line.endswith("\n"):
                    raise ValueError("incomplete record")
                row = json.loads(line)
                if not isinstance(row, dict) or type(row.get("v")) is not int or row["v"] != 1:
                    raise ValueError("unsupported record")
                ident = label(row["id"])
                stamp = datetime.fromisoformat(row["recorded_at"])
                if stamp.utcoffset() != timezone.utc.utcoffset(None):
                    raise ValueError("expected UTC timestamp")
                if row["kind"] == "forecast":
                    if ident in forecasts:
                        raise ValueError("duplicate forecast")
                    probability(row["p"])
                    label(row["estimator"])
                    forecasts[ident] = row
                elif row["kind"] == "resolution":
                    y = row["outcome"]
                    if (ident not in forecasts or ident in outcomes
                            or type(y) is not int or y not in (0, 1)):
                        raise ValueError("invalid or duplicate resolution")
                    label(row["source"])
                    if stamp < datetime.fromisoformat(forecasts[ident]["recorded_at"]):
                        raise ValueError("resolution precedes forecast")
                    outcomes[ident] = y
                else:
                    raise ValueError("unknown record kind")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid JSONL record {i}: {exc}") from exc
    return forecasts, outcomes


def append(path, row, stamp=None):
    data = json.dumps(dict(v=1, recorded_at=stamp or now(), **row), allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def scores(forecasts, outcomes, estimator=None):
    selected = [r for r in forecasts.values()
                if estimator is None or r["estimator"] == estimator]
    pairs = [(r["p"], outcomes[r["id"]]) for r in selected if r["id"] in outcomes]
    n = len(pairs)
    impossible = any((p == 0 and y == 1) or (p == 1 and y == 0) for p, y in pairs)
    loss = None
    if n and not impossible:
        loss = math.fsum(-math.log(p) if y else -math.log1p(-p) for p, y in pairs) / n
    return dict(estimator=estimator, resolved=n, pending=len(selected) - n,
                brier=math.fsum((p-y)**2 for p, y in pairs) / n if n else None,
                log_loss=loss, infinite_log_loss=impossible,
                mean_forecast=math.fsum(p for p, _ in pairs) / n if n else None,
                event_rate=math.fsum(y for _, y in pairs) / n if n else None,
                baseline_brier=.25 if n else None,
                baseline_log_loss=math.log(2) if n else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--file", type=Path, default=Path.home() / ".brier" / "forecasts.jsonl")
    sub = cli.add_subparsers(dest="command", required=True)
    log = sub.add_parser("log")
    log.add_argument("id")
    log.add_argument("p", type=float)
    log.add_argument("--estimator", default="default")
    log.add_argument("--question")
    resolve = sub.add_parser("resolve")
    resolve.add_argument("id")
    resolve.add_argument("outcome", type=int, choices=(0, 1))
    resolve.add_argument("--source", required=True)
    sub.add_parser("score").add_argument("--estimator")
    args = cli.parse_args()
    path = args.file.expanduser().resolve()
    try:
        with locked(path):
            forecasts, outcomes = replay(path)
            if args.command == "log":
                if label(args.id) in forecasts:
                    raise ValueError("forecast ID already exists")
                row = dict(kind="forecast", id=args.id, p=probability(args.p),
                           estimator=label(args.estimator), question=args.question)
                append(path, row)
                result = dict(logged=args.id)
            elif args.command == "resolve":
                if args.id not in forecasts or args.id in outcomes:
                    raise ValueError("unknown or already resolved forecast")
                stamp = now()
                if datetime.fromisoformat(stamp) < datetime.fromisoformat(forecasts[args.id]["recorded_at"]):
                    raise ValueError("system clock precedes forecast")
                append(path, dict(kind="resolution", id=args.id, outcome=args.outcome,
                                  source=label(args.source)), stamp=stamp)
                result = dict(resolved=args.id)
            else:
                result = scores(forecasts, outcomes, args.estimator)
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError) as exc:
        cli.exit(1, f"brier: {exc}\n")


if __name__ == "__main__":
    main()
