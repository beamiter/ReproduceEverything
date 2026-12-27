#!/usr/bin/env python3
"""Run the recorded R2D2 cue experiment, restarting a lost or stalled local learner."""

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
    from .check_all import ROOT, stop_process
else:
    from check_all import ROOT, stop_process

BATCHES = 20
DEMO_EXIT = 86
NUMBER = rb'[-+]?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?'
BATCH_ROW = re.compile(rb'arrival=([0-9]+) actor=([12]) batch=([0-9]+) '
                       rb'policy_version=([0-9]+) lag_updates=([0-9]+) mean_return=' + NUMBER)
SUMMARY = (
    rb'workers=\[[0-9]+, [0-9]+\] steps=1600 sequences=320 updates=200',
    rb'report_Q_by_cue=\[' + NUMBER + b' ' + NUMBER + b'; ' + NUMBER + b' ' + NUMBER + rb'\]',
    rb'visible=2/2 masked=1/2 report_Q_max_error=' + NUMBER,
)


def adopt_workers():
    # Julia's local workers start their own sessions. On Linux this
    # standalone CLI can take ownership if the learner dies before rmprocs.
    if sys.platform != 'linux' or __name__ != '__main__':
        return False
    import ctypes
    pr_set_child_subreaper = 36
    if ctypes.CDLL(None, use_errno=True).prctl(pr_set_child_subreaper, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), 'could not enable orphan worker cleanup')
    return True


def reap_workers():
    """Reap only children of this single-attempt supervisor after its learner exits."""
    start = time.monotonic()
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid:
            continue
        elapsed = time.monotonic() - start
        if elapsed > 5:
            raise RuntimeError('worker cleanup timed out, refusing to start another learner')
        # Some kernels lack /proc/self/task/*/children. waitid verifies
        # parentage in the kernel. WNOWAIT reserves the child's PID until
        # this single-threaded parent reaps it on the next pass.
        for name in os.listdir('/proc'):
            if not name.isdecimal():
                continue
            try:
                child = int(name)
                if os.waitid(os.P_PID, child, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                    os.kill(child, signal.SIGTERM if elapsed < 1 else signal.SIGKILL)
            except (ChildProcessError, ProcessLookupError):
                continue
        time.sleep(0.05)


class BatchWatchdog:
    """Track completed updates independently of the learner's arrival log."""

    def __init__(self, directory, attempt, start, startup_timeout, stall_timeout):
        self.path = directory / f'attempt-{attempt}.progress'
        self.path.touch(exist_ok=False)
        self.start = self.completed = start
        self.expected = b''.join(f'{i}\n'.encode() for i in range(start + 1, BATCHES + 1))
        self.stall_timeout = stall_timeout
        self.deadline = time.monotonic() + startup_timeout

    def observe(self):
        # At most twenty records. A partial final write is permissible,
        # but never extends the deadline until its newline is visible.
        data = self.path.read_bytes()
        completed = self.start + data.count(b'\n')
        if not self.expected.startswith(data) or completed < self.completed:
            raise ValueError(f'inconsistent batch progress in {self.path}')
        if completed > self.completed:
            self.completed = completed
            self.deadline = time.monotonic() + self.stall_timeout

    def wait_seconds(self):
        self.observe()
        return min(0.25, self.stall_timeout, self.deadline - time.monotonic())


def run_attempt(command, directory, attempt, cancelled, adopted, watchdog):
    """Keep partial output for diagnosis, separate from the completed run."""
    env = dict(os.environ, JULIA_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    with (directory / f'attempt-{attempt}.log').open('xb') as out, \
            (directory / f'attempt-{attempt}.err').open('xb') as err:
        child = subprocess.Popen(command, stdout=out, stderr=err, env=env,
                                 start_new_session=(os.name == 'posix'))
        try:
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
        finally:
            stop_process(child)
            if adopted:
                reap_workers()


def collect_rows(path, committed, start, end):
    """Keep only rows covered by a published checkpoint or a clean exit."""
    if start == end:
        return committed
    lines = path.read_bytes().splitlines(keepends=True)
    count = end - start + int(start == 0)
    if end == BATCHES:
        count += len(SUMMARY)
        if len(lines) != count:
            raise ValueError(f'unexpected final log length in {path}')
    if len(lines) < count or any(not row.endswith(b'\n') for row in lines[:count]):
        raise ValueError(f'incomplete rows in {path}')
    rows = committed + lines[:count]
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


def supervise(args, cancelled):
    adopted = adopt_workers()
    directory = args.directory.absolute()
    # Never discover or deserialize checkpoints from a previous invocation.
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    command = [args.julia, '-O0', '--startup-file=no', f'--project={ROOT / "rl"}',
               str(ROOT / 'examples/r2d2_supervised.jl'), str(directory), str(args.interval)]
    rows = []
    start = 0
    for attempt in range(1, args.max_restarts + 2):
        if cancelled():
            raise KeyboardInterrupt
        crash = args.crash_after if attempt == 1 and args.crash_after else 0
        print(f'attempt={attempt} start_batch={start} crash_after={crash}', file=sys.stderr, flush=True)
        launch = command + [str(start), str(crash)]
        watchdog = None
        if args.stall_timeout is not None:
            watchdog = BatchWatchdog(directory, attempt, start, args.startup_timeout, args.stall_timeout)
            stall = args.stall_after if attempt == 1 and args.stall_after else 0
            launch.extend([str(attempt), str(stall)])
        code = run_attempt(launch, directory, attempt, cancelled, adopted, watchdog)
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
            tmp = directory / 'training.tmp'
            tmp.write_bytes(data)
            tmp.replace(directory / 'training.log')
            sys.stdout.buffer.write(data)
            print(f'attempt={attempt} complete batches={BATCHES}', file=sys.stderr)
            return

        # Do not conceal application errors, incompatible files or user stops.
        if code not in (None, DEMO_EXIT) and not (os.name == 'posix' and code == -signal.SIGKILL):
            raise RuntimeError(f'learner exit {code}, see {path.with_suffix(".err")}')
        reason = 'timeout' if code is None else code
        if attempt > args.max_restarts:
            raise RuntimeError(f'restart limit reached after learner exit {reason}, see {path}')
        # A killed learner may already have printed part of a later batch.
        # The Julia writer flushes its log before publishing a whole file.
        saved = max((i for i in range(args.interval, BATCHES, args.interval)
                     if (directory / f'checkpoint-{i}.jls').is_file()), default=0)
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
    parser.add_argument('directory', type=Path, help='new directory for checkpoints and logs')
    parser.add_argument('--julia', default=os.environ.get('JULIA', 'julia'))
    parser.add_argument('--interval', type=int, default=5, help='save every N batches (default 5)')
    parser.add_argument('--max-restarts', type=int, default=2)
    parser.add_argument('--stall-timeout', type=float, metavar='SECONDS',
                        help='restart after this long without a completed batch (disabled by default)')
    parser.add_argument('--startup-timeout', type=float, metavar='SECONDS',
                        help='time for the first batch of each attempt (default max(300, stall timeout))')
    demo = parser.add_mutually_exclusive_group()
    demo.add_argument('--crash-after', type=int, help='simulate one learner exit after batch N')
    demo.add_argument('--stall-after', type=int,
                      help='stall once after batch N (requires --stall-timeout below 3600s)')
    args = parser.parse_args()
    if not 1 <= args.interval < BATCHES or args.max_restarts < 0:
        parser.error('interval must be 1..19 and max-restarts must be nonnegative')
    if args.crash_after is not None and not 1 <= args.crash_after < BATCHES:
        parser.error('crash-after must be 1..19')
    if args.stall_after is not None and not 1 <= args.stall_after < BATCHES:
        parser.error('stall-after must be 1..19')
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
