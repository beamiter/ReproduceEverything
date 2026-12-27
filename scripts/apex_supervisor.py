#!/usr/bin/env python3
"""Run the Ape-X payout experiment or resume a trusted local run."""

import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
import re
import signal
import sys

if __package__:
    from .apex_run import (BATCHES, PER_BATCH, UPDATES, finish_attempt, latest_checkpoint,
                            new_history, read_history, save_history)
    from .r2d2_run import ROOT, publish, run_directory
    from .r2d2_supervisor import (DEMO_EXIT, ProgressWatchdog, add_timeout_options,
                                  configure_timeouts, run_attempt)
else:
    from apex_run import (BATCHES, PER_BATCH, UPDATES, finish_attempt, latest_checkpoint,
                           new_history, read_history, save_history)
    from r2d2_run import ROOT, publish, run_directory
    from r2d2_supervisor import (DEMO_EXIT, ProgressWatchdog, add_timeout_options,
                                 configure_timeouts, run_attempt)


UPDATE = re.compile(rb'update=([1-9][0-9]{0,2}) sha256=[0-9a-f]{64}')
PAYOUT = re.compile(
    rb'seed=941 discount=0\.9 delayed_eps_0\.1=(\d+)/128 delayed_eps_0\.8=(\d+)/128 '
    rb'max_lag=48 Q_now=(\S+) Q_later=(\S+) greedy=2 max_error=(\S+)')
COMPLETE = re.compile(
    rb'complete updates=256 inserted=768 sampled=8192 updated=8192 stale=0 sha256=[0-9a-f]{64}')


def check_summary(rows):
    match = PAYOUT.fullmatch(rows[0])
    if not match or (len(rows) == 2 and not COMPLETE.fullmatch(rows[1])):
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
    rows, summary = check_lines(lines, path, start, success, seen)
    return rows, summary, sha256(data).hexdigest()


def check_lines(lines, path, start, success, seen):
    """Validate complete records from either a learner log or a portable review."""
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
    if summary:
        check_summary(summary)
        for n, row in enumerate(summary, UPDATES + 1):
            if seen.setdefault(n, row) != row:
                raise ValueError(f'replayed final report differs in {path}')
    return rows, summary


def update_watchdog(path, start, seen, args):
    # The bounded log already contains a flushed digest for each update.
    # Use the same parser as recovery, ignoring a final partial write.
    def completed_updates():
        rows, _, _ = read_attempt(path, start, False, seen)
        return start * PER_BATCH + len(rows)

    return ProgressWatchdog(path, start * PER_BATCH, args.startup_timeout,
                            args.stall_timeout, completed_updates)


def check_boundary(start, completed, saved, interval, interruption):
    # A signal can arrive on either side of publication, but the next
    # update cannot precede it. Both injected interruptions precede it.
    required = max(0, completed - 1) // (interval * PER_BATCH) * interval
    if not max(start, required) <= saved <= completed // PER_BATCH:
        raise ValueError('checkpoint does not match the completed updates')
    if interruption and (completed > interruption
                         or (completed == interruption and saved != required)):
        raise ValueError('requested interruption was not observed')


def verified_attempts(directory, record, saved, seen, *, complete=False):
    """Check all replayed work and boundaries before resuming or auditing a run."""
    for number, item in enumerate(record['attempts'], 1):
        start, end = item['start'], item.get('end', saved)
        final = complete and number == len(record['attempts'])
        if final and 'end' not in item:
            raise ValueError('published result without a recorded final attempt')
        path = directory / f'attempt-{number}.log'
        # A supervisor can die after reserving a number but before opening
        # either log. Such an attempt cannot have published any checkpoints.
        if not final and start == end and not path.exists() and not path.with_suffix('.err').exists():
            rows, summary, digest = [], [], None
        else:
            rows, summary, digest = read_attempt(path, start, final, seen)
        demo = (record.get('crash_after') or record.get('stall_after')) if number == 1 else None
        check_boundary(start, start * PER_BATCH + len(rows), end, record['interval'], demo)
        # finish_attempt fills a pending reservation in memory only. Keep
        # track of which attempts already had hashes on disk.
        recorded = 'end' in item
        finish_attempt(directory, record, number, end, digest)
        yield start, end, rows, summary, recorded


def restore(directory, interval, seen):
    record, saved = read_history(directory, interval)
    committed = []
    for start, end, rows, _, _ in verified_attempts(directory, record, saved, seen):
        committed.extend(rows[:(end - start) * PER_BATCH])
    return record, saved, committed


def train(args, directory, lock_fd, cancelled):
    seen = {}
    if args.resume:
        record, start, committed = restore(directory, args.interval, seen)
        print(f"resume attempts={len(record['attempts'])} checkpoint_batch={start} "
              f"resume_at={start * PER_BATCH + 1}", file=sys.stderr, flush=True)
    else:
        record = new_history(args.interval or 4, args.crash_after, args.stall_after)
        start, committed = 0, []
    interval = record['interval']
    command = [args.julia, '-O0', '--startup-file=no', f'--project={ROOT / "rl"}',
               str(ROOT / 'examples/apex_supervised.jl'), str(directory), str(interval)]
    for retry in range(args.max_restarts + 1):
        if cancelled():
            raise KeyboardInterrupt
        # Reserve a unique log number before opening either file.
        record['attempts'].append({'start': start})
        save_history(directory, record)
        attempt = len(record['attempts'])
        crash = args.crash_after if attempt == 1 else None
        stall = args.stall_after if attempt == 1 else None
        path = directory / f'attempt-{attempt}.log'
        launch = command + [str(start), str(crash or 0)]
        if stall:
            launch.append(str(stall))
        print(f'attempt={attempt} resume_at={start * PER_BATCH + 1} crash_after={crash or 0}'
              + (f' stall_after={stall}' if stall else ''), file=sys.stderr, flush=True)
        watchdog = update_watchdog(path, start, seen, args) if args.stall_timeout else None
        code = run_attempt(launch, directory, attempt, cancelled, lock_fd, watchdog)
        if cancelled():
            raise KeyboardInterrupt
        killed = os.name == 'posix' and code == -signal.SIGKILL
        if code not in (None, 0) and not killed and not (crash and code == DEMO_EXIT):
            raise RuntimeError(f'learner exit {code}, see {path.with_suffix(".err")}')
        rows, summary, digest = read_attempt(path, start, code == 0, seen)
        completed = start * PER_BATCH + len(rows)
        # Cleanup can race a final write. The demo must time out at the
        # requested update itself, not merely find it in the log afterward.
        if stall and (code is not None or watchdog.completed != stall):
            raise ValueError('requested stall was not observed')
        if watchdog:
            watchdog.observe(completed)
        saved = latest_checkpoint(directory, interval)
        check_boundary(start, completed, saved, interval, crash or stall)
        if crash and not killed and (code != DEMO_EXIT or completed != crash):
            raise ValueError('requested interruption was not observed')
        finish_attempt(directory, record, attempt, saved, digest)
        save_history(directory, record)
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
        reason = 'timeout' if code is None else code
        if retry == args.max_restarts:
            raise RuntimeError(f'restart limit reached after learner exit {reason}, see {path}')
        committed.extend(rows[:(saved - start) * PER_BATCH])
        print(f'attempt={attempt} exit={reason} completed={completed} checkpoint_batch={saved} '
              f'recompute={completed - saved * PER_BATCH}', file=sys.stderr, flush=True)
        start = saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='private directory for checkpoints and logs')
    parser.add_argument('--julia', default=os.environ.get('JULIA', 'julia'))
    parser.add_argument('--resume', action='store_true',
                        help='continue an unfinished run in your own trusted directory (POSIX)')
    parser.add_argument('--interval', type=int,
                        help='checkpoint every N batches (default 4, inherited on resume)')
    parser.add_argument('--max-restarts', type=int, default=2,
                        help='automatic retries in this invocation (default 2)')
    add_timeout_options(parser, 'update')
    demo = parser.add_mutually_exclusive_group()
    demo.add_argument('--crash-after', type=int, metavar='UPDATE',
                      help='exit the first learner after this update, before checkpointing')
    demo.add_argument('--stall-after', type=int, metavar='UPDATE',
                      help='pause the first learner after this update (requires --stall-timeout)')
    args = parser.parse_args()
    if args.resume and (args.crash_after is not None or args.stall_after is not None):
        parser.error('resume cannot inject a crash or stall')
    if (args.interval is not None and not 1 <= args.interval < BATCHES) or args.max_restarts < 0:
        parser.error('interval must be 1..15 and max-restarts must be nonnegative')
    if args.crash_after is not None and not 1 <= args.crash_after < UPDATES:
        parser.error('crash-after must be 1..255')
    if args.stall_after is not None and not 1 <= args.stall_after < UPDATES:
        parser.error('stall-after must be 1..255')
    configure_timeouts(parser, args)

    received = None

    def cancel(signum, _frame):
        nonlocal received
        received = signum

    signal.signal(signal.SIGINT, cancel)
    signal.signal(signal.SIGTERM, cancel)
    try:
        directory = args.directory.absolute()
        with run_directory(directory, args.resume) as lock_fd:
            train(args, directory, lock_fd, lambda: received is not None)
    except KeyboardInterrupt:
        return 128 + (received or signal.SIGINT)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f'Ape-X supervisor stopped: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
