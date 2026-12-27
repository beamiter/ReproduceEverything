#!/usr/bin/env python3
"""Run the recorded R2D2 cue experiment or resume a trusted local run."""

import argparse
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

if __package__:
    from .check_all import ROOT
    from .r2d2_guard import guarded_learner
    from .r2d2_run import (BATCHES, attempt_ranges, latest_checkpoint, new_history,
                           publish, read_history, record_attempt, run_directory)
else:
    from check_all import ROOT
    from r2d2_guard import guarded_learner
    from r2d2_run import (BATCHES, attempt_ranges, latest_checkpoint, new_history,
                          publish, read_history, record_attempt, run_directory)

DEMO_EXIT = 86
NUMBER = rb'[-+]?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?'
BATCH_ROW = re.compile(rb'arrival=([0-9]+) actor=([12]) batch=([0-9]+) '
                       rb'policy_version=([0-9]+) lag_updates=([0-9]+) mean_return=' + NUMBER)
SUMMARY = (
    rb'workers=\[[0-9]+, [0-9]+\] steps=1600 sequences=320 updates=200',
    rb'report_Q_by_cue=\[' + NUMBER + b' ' + NUMBER + b'; ' + NUMBER + b' ' + NUMBER + rb'\]',
    rb'visible=2/2 masked=1/2 report_Q_max_error=' + NUMBER,
)


def completed_batches(path, start):
    # At most twenty records. Ignore a partial final write until its
    # newline arrives. Use the same validation when recovering an old run.
    expected = b''.join(f'{i}\n'.encode() for i in range(start + 1, BATCHES + 1))
    with path.open('rb') as stream:
        data = stream.read(len(expected) + 1)
    if not expected.startswith(data):
        raise ValueError(f'inconsistent batch progress in {path}')
    return start + data.count(b'\n')


class ProgressWatchdog:
    """Use the startup deadline until one complete unit of work is observed."""

    def __init__(self, path, start, startup_timeout, stall_timeout, read_completed):
        self.path = path
        self.read_completed = read_completed
        self.start = self.completed = start
        self.stall_timeout = stall_timeout
        self.deadline = time.monotonic() + startup_timeout

    def observe(self, completed=None):
        if completed is None:
            completed = self.read_completed()
        if completed < self.completed:
            raise ValueError(f'inconsistent progress in {self.path}')
        if completed > self.completed:
            self.completed = completed
            self.deadline = time.monotonic() + self.stall_timeout

    def wait_seconds(self):
        self.observe()
        return min(0.25, self.stall_timeout, self.deadline - time.monotonic())


class BatchWatchdog(ProgressWatchdog):
    """The cue learner flushes one progress row after each batch."""

    def __init__(self, directory, attempt, start, startup_timeout, stall_timeout):
        path = directory / f'attempt-{attempt}.progress'
        path.touch(exist_ok=False)
        super().__init__(path, start, startup_timeout, stall_timeout,
                         lambda: completed_batches(path, start))


def add_timeout_options(parser, unit):
    parser.add_argument('--stall-timeout', type=float, metavar='SECONDS',
                        help=f'restart after this long without a completed {unit} (disabled by default)')
    parser.add_argument('--startup-timeout', type=float, metavar='SECONDS',
                        help=f'time for the first {unit} of each attempt (default max(300, stall timeout))')


def configure_timeouts(parser, args):
    for seconds in (args.startup_timeout, args.stall_timeout):
        if seconds is not None and not (math.isfinite(seconds) and seconds > 0):
            parser.error('timeouts must be positive and finite')
    if args.stall_timeout is None:
        if args.startup_timeout is not None or args.stall_after is not None:
            parser.error('startup-timeout and stall-after require --stall-timeout')
    else:
        if args.stall_after is not None and args.stall_timeout >= 3600:
            parser.error('stall-after requires a stall-timeout below the one-hour demo limit')
        if args.startup_timeout is None:
            args.startup_timeout = max(300, args.stall_timeout)


def run_attempt(command, directory, attempt, cancelled, lock_fd, watchdog):
    """Keep partial output for diagnosis, separate from the completed run."""
    env = dict(os.environ, JULIA_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    with (directory / f'attempt-{attempt}.log').open('xb') as out, \
            (directory / f'attempt-{attempt}.err').open('xb') as err:
        with guarded_learner(command, out, err, env, lock_fd) as child:
            while not cancelled():
                delay = watchdog.wait_seconds() if watchdog else 0.25
                if delay <= 0:
                    if child.poll() is not None:
                        return child.returncode
                    phase = 'startup' if watchdog.completed == watchdog.start else 'stall'
                    print(f'attempt={attempt} timeout={phase} completed={watchdog.completed}',
                          file=sys.stderr, flush=True)
                    return None
                try:
                    return child.wait(timeout=delay)
                except subprocess.TimeoutExpired:
                    pass
            raise KeyboardInterrupt


def collect_rows(path, committed, start, end):
    """Keep only rows covered by a published checkpoint or a clean exit."""
    if start == end:
        return committed
    count = end - start + int(start == 0)
    if end == BATCHES:
        count += len(SUMMARY)
    # Only read the committed prefix. An interrupted process may have
    # written an arbitrarily large diagnostic tail beyond this checkpoint.
    with path.open('rb') as stream:
        lines = [stream.readline(4096) for _ in range(count)]
        if end == BATCHES and stream.read(1):
            raise ValueError(f'unexpected final log length in {path}')
    if any(not row.endswith(b'\n') for row in lines):
        raise ValueError(f'incomplete rows in {path}')
    rows = committed + lines
    if rows[0] != b'network_seed=933 replay_seed=934\n':
        raise ValueError(f'unexpected seed in {path}')

    # Check the boundary between attempts too. A replayed batch may have
    # been dispatched several updates before the checkpoint was written.
    counts, versions = [0, 0], [0, 0]
    for index, row in enumerate(rows[1:end + 1], 1):
        match = BATCH_ROW.fullmatch(row.rstrip(b'\r\n'))
        if not match:
            raise ValueError(f'incomplete batch {index} in {path}')
        arrival, actor, batch, version, lag = map(int, match.groups())
        i = actor - 1
        counts[i] += 1
        updates = (index - 1) * 10
        if (arrival, batch, version, lag) != (index, counts[i], versions[i], updates - versions[i]):
            raise ValueError(f'inconsistent batch {index} in {path}')
        versions[i] = updates
    if end == BATCHES:
        if counts != [10, 10] or not all(re.fullmatch(pattern, row.rstrip(b'\r\n'))
                                        for pattern, row in zip(SUMMARY, rows[end + 1:])):
            raise ValueError(f'invalid final report in {path}')
    return rows


def restore(directory, interval, *, transfer=False):
    record, saved = read_history(directory, interval, transfer=transfer)
    rows = []
    for number, start, end, watched in attempt_ranges(record, saved):
        # A supervisor can die after reserving a number but before opening
        # the logs. Such an attempt cannot have advanced the checkpoint.
        progress = directory / f'attempt-{number}.progress'
        if watched and (end > start or progress.exists()):
            if completed_batches(progress, start) < end:
                raise ValueError(f'checkpoint ahead of reported progress in {progress}')
        rows = collect_rows(directory / f'attempt-{number}.log', rows, start, end)
    return record, saved, rows


def supervise(args, cancelled):
    directory = args.directory.absolute()
    with run_directory(directory, args.resume) as lock_fd:
        run_training(args, cancelled, directory, lock_fd)


def run_training(args, cancelled, directory, lock_fd):
    if args.resume:
        record, start, rows = restore(directory, args.interval)
        print(f"resume attempts={len(record['attempts'])} checkpoint={start} resume_at={start + 1}",
              file=sys.stderr, flush=True)
    else:
        record, start, rows = new_history(args.interval or 5), 0, []
    interval = record['interval']
    command = [args.julia, '-O0', '--startup-file=no', f'--project={ROOT / "rl"}',
               str(ROOT / 'examples/r2d2_supervised.jl'), str(directory), str(interval)]
    for retry in range(args.max_restarts + 1):
        if cancelled():
            raise KeyboardInterrupt
        record_attempt(directory, record, start, args.stall_timeout is not None)
        attempt = len(record['attempts'])
        crash = args.crash_after if attempt == 1 and args.crash_after else 0
        print(f'attempt={attempt} start_batch={start} crash_after={crash}', file=sys.stderr, flush=True)
        launch = command + [str(start), str(crash)]
        watchdog = None
        if args.stall_timeout is not None:
            watchdog = BatchWatchdog(directory, attempt, start, args.startup_timeout, args.stall_timeout)
            stall = args.stall_after if attempt == 1 and args.stall_after else 0
            launch.extend([str(attempt), str(stall)])
        code = run_attempt(launch, directory, attempt, cancelled, lock_fd, watchdog)
        if cancelled():
            raise KeyboardInterrupt
        path = directory / f'attempt-{attempt}.log'
        if watchdog:
            watchdog.observe()
            if code == 0 and watchdog.completed != BATCHES:
                raise ValueError(f'incomplete progress in {watchdog.path}')
        if code == 0:
            rows = collect_rows(path, rows, start, BATCHES)
            data = b''.join(rows)
            publish(directory / 'training.log', data)
            sys.stdout.buffer.write(data)
            print(f'attempt={attempt} complete batches={BATCHES}', file=sys.stderr)
            return

        # Do not conceal application errors, incompatible files or user stops.
        if code not in (None, DEMO_EXIT) and not (os.name == 'posix' and code == -signal.SIGKILL):
            raise RuntimeError(f'learner exit {code}, see {path.with_suffix(".err")}')
        reason = 'timeout' if code is None else code
        if retry == args.max_restarts:
            raise RuntimeError(f'restart limit reached after learner exit {reason}, see {path}')
        # A killed learner may already have printed part of a later batch.
        # The Julia writer flushes its log before publishing a whole file.
        saved = latest_checkpoint(directory, interval)
        if saved < start:
            raise RuntimeError('last committed checkpoint disappeared')
        if watchdog and saved > watchdog.completed:
            raise ValueError('checkpoint ahead of reported progress')
        rows = collect_rows(path, rows, start, saved)
        print(f'attempt={attempt} exit={reason} checkpoint={saved} resume_at={saved + 1}',
              file=sys.stderr, flush=True)
        start = saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='private directory for checkpoints and logs')
    parser.add_argument('--julia', default=os.environ.get('JULIA', 'julia'))
    parser.add_argument('--resume', action='store_true',
                        help='continue an unfinished run in your own trusted directory (POSIX)')
    parser.add_argument('--interval', type=int,
                        help='save every N batches (default 5, inherited on resume)')
    parser.add_argument('--max-restarts', type=int, default=2,
                        help='automatic retries in this invocation (default 2)')
    add_timeout_options(parser, 'batch')
    demo = parser.add_mutually_exclusive_group()
    demo.add_argument('--crash-after', type=int, help='simulate one learner exit after batch N')
    demo.add_argument('--stall-after', type=int,
                      help='stall once after batch N (requires --stall-timeout below 3600s)')
    args = parser.parse_args()
    if args.resume and (args.crash_after is not None or args.stall_after is not None):
        parser.error('resume cannot inject a crash or stall')
    if (args.interval is not None and not 1 <= args.interval < BATCHES) or args.max_restarts < 0:
        parser.error('interval must be 1..19 and max-restarts must be nonnegative')
    if args.crash_after is not None and not 1 <= args.crash_after < BATCHES:
        parser.error('crash-after must be 1..19')
    if args.stall_after is not None and not 1 <= args.stall_after < BATCHES:
        parser.error('stall-after must be 1..19')
    configure_timeouts(parser, args)

    # Record cancellation even when a signal arrives while Popen is returning.
    received = None

    def cancel(signum, _frame):
        nonlocal received
        received = signum

    signal.signal(signal.SIGINT, cancel)
    signal.signal(signal.SIGTERM, cancel)
    try:
        supervise(args, lambda: received is not None)
    except KeyboardInterrupt:
        return 128 + (received or signal.SIGINT)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f'R2D2 supervisor stopped: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
