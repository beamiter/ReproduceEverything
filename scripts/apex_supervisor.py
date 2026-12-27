#!/usr/bin/env python3
"""Run the Ape-X payout experiment and restart a lost learner from its last full batch checkpoint."""

import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
import re
import signal
import stat
import sys

if __package__:
    from .r2d2_run import ROOT, publish, run_directory
    from .r2d2_supervisor import DEMO_EXIT, run_attempt
else:
    from r2d2_run import ROOT, publish, run_directory
    from r2d2_supervisor import DEMO_EXIT, run_attempt


BATCHES = 16
PER_BATCH = 16
UPDATES = BATCHES * PER_BATCH
UPDATE = re.compile(rb'update=([1-9][0-9]{0,2}) sha256=[0-9a-f]{64}')
PAYOUT = re.compile(
    rb'seed=941 discount=0\.9 delayed_eps_0\.1=(\d+)/128 delayed_eps_0\.8=(\d+)/128 '
    rb'max_lag=48 Q_now=(\S+) Q_later=(\S+) greedy=2 max_error=(\S+)')
COMPLETE = re.compile(
    rb'complete updates=256 inserted=768 sampled=8192 updated=8192 stale=0 sha256=[0-9a-f]{64}')


def latest_checkpoint(directory, interval):
    """Only a contiguous sequence of published, private files can advance recovery."""
    paths = set(directory.glob('checkpoint-*.jls'))
    saved = 0
    for batch in range(interval, BATCHES, interval):
        path = directory / f'checkpoint-{batch}.jls'
        if path not in paths:
            break
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size or (
                os.name == 'posix' and (info.st_uid != os.geteuid() or info.st_mode & 0o077)):
            raise ValueError(f'invalid checkpoint file {path}')
        paths.remove(path)
        saved = batch
    if paths:
        raise ValueError('unexpected checkpoint or gap in checkpoint history')
    return saved


def check_summary(rows):
    match = PAYOUT.fullmatch(rows[0])
    if not match or not COMPLETE.fullmatch(rows[1]):
        raise ValueError('missing or malformed final report')
    low, high, now, later, error = match.groups()
    now, later, error = float(now), float(later), float(error)
    # The two Q values are rounded to seven decimals in the Julia example.
    if (max(int(low), int(high)) > 128 or not all(map(math.isfinite, (now, later, error)))
            or not 0 <= error < 0.02 or max(abs(now - 0.5), abs(later - 0.81)) > error + 1e-7):
        raise ValueError('inconsistent payout report')


def read_attempt(path, start, success, seen):
    """Check every complete row, even work after the most recent checkpoint."""
    with path.open('rb') as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError(f'oversized trace in {path}')
    lines = data.split(b'\n')
    tail = lines.pop()
    if success and tail:
        raise ValueError(f'incomplete final line in {path}')
    first = start * PER_BATCH + 1
    count = UPDATES - first + 1
    if len(lines) > count + 2 or (success and len(lines) != count + 2):
        raise ValueError(f'unexpected trace length in {path}')
    rows, summary = lines[:count], lines[count:]
    for n, row in enumerate(rows, first):
        match = UPDATE.fullmatch(row)
        if not match or int(match[1]) != n:
            raise ValueError(f'invalid update {n} in {path}')
        if seen.setdefault(n, row) != row:
            raise ValueError(f'replayed update {n} differs in {path}')
    if success:
        check_summary(summary)
    return rows, summary


def train(args, directory, lock_fd, cancelled):
    command = [args.julia, '-O0', '--startup-file=no', f'--project={ROOT / "rl"}',
               str(ROOT / 'examples/apex_supervised.jl'), str(directory), str(args.interval)]
    start, committed, seen = 0, [], {}
    for attempt in range(1, args.max_restarts + 2):
        if cancelled():
            raise KeyboardInterrupt
        crash = args.crash_after if attempt == 1 else None
        print(f'attempt={attempt} resume_at={start * PER_BATCH + 1} crash_after={crash or 0}',
              file=sys.stderr, flush=True)
        code = run_attempt(command + [str(start), str(crash or 0)], directory, attempt,
                           cancelled, lock_fd, None)
        if cancelled():
            raise KeyboardInterrupt
        path = directory / f'attempt-{attempt}.log'
        killed = os.name == 'posix' and code == -signal.SIGKILL
        if code and not killed and not (crash and code == DEMO_EXIT):
            raise RuntimeError(f'learner exit {code}, see {path.with_suffix(".err")}')
        rows, summary = read_attempt(path, start, code == 0, seen)
        completed = start * PER_BATCH + len(rows)
        saved = latest_checkpoint(directory, args.interval)
        # The injected exit fires before publication. A signal can arrive on
        # either side of it, but the next update cannot precede publication.
        cadence = args.interval * PER_BATCH
        required = max(0, completed - 1) // cadence * args.interval
        if not max(start, required) <= saved <= completed // PER_BATCH:
            raise ValueError('checkpoint does not match the completed updates')
        if crash and not killed and (code != DEMO_EXIT or completed != crash or saved != required):
            raise ValueError('requested interruption was not observed')
        if code == 0:
            data = b'\n'.join(committed + rows + summary) + b'\n'
            if cancelled():
                raise KeyboardInterrupt
            publish(directory / 'result.log', data)
            print(*(line.decode('ascii') for line in summary), sep='\n')
            print(f'attempts={attempt} trace_sha256={sha256(data).hexdigest()}')
            return

        # A failed learner may have advanced the model and replay after the
        # last save. Only retain that prefix, but compare all repeated hashes.
        if attempt > args.max_restarts:
            raise RuntimeError(f'restart limit reached after learner exit {code}, see {path}')
        committed.extend(rows[:(saved - start) * PER_BATCH])
        print(f'attempt={attempt} exit={code} completed={completed} checkpoint_batch={saved} '
              f'recompute={completed - saved * PER_BATCH}', file=sys.stderr, flush=True)
        start = saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='new private run directory')
    parser.add_argument('--julia', default=os.environ.get('JULIA', 'julia'))
    parser.add_argument('--interval', type=int, default=4, help='checkpoint every N batches (default 4)')
    parser.add_argument('--max-restarts', type=int, default=2, help='automatic retries (default 2)')
    parser.add_argument('--crash-after', type=int, metavar='UPDATE',
                        help='exit the first learner after this update, before checkpointing')
    args = parser.parse_args()
    if not 1 <= args.interval < BATCHES or args.max_restarts < 0:
        parser.error('interval must be 1..15 and max-restarts must be nonnegative')
    if args.crash_after is not None and not 1 <= args.crash_after < UPDATES:
        parser.error('crash-after must be 1..255')

    received = None

    def cancel(signum, _frame):
        nonlocal received
        received = signum

    signal.signal(signal.SIGINT, cancel)
    signal.signal(signal.SIGTERM, cancel)
    try:
        directory = args.directory.absolute()
        with run_directory(directory, False) as lock_fd:
            train(args, directory, lock_fd, lambda: received is not None)
    except KeyboardInterrupt:
        return 128 + (received or signal.SIGINT)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f'Ape-X supervisor stopped: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
