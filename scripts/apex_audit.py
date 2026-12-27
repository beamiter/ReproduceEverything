#!/usr/bin/env python3
"""Check a private Ape-X payout run offline, without starting Julia or loading model state."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys

# Running the standalone command should not write bytecode beside the sources.
if __name__ == '__main__':
    sys.dont_write_bytecode = True

if __package__:
    from .apex_run import PER_BATCH, UPDATES, private_file, read_history
    from .apex_supervisor import read_attempt, verified_attempts
    from .r2d2_run import run_directory
else:
    from apex_run import PER_BATCH, UPDATES, private_file, read_history
    from apex_supervisor import read_attempt, verified_attempts
    from r2d2_run import run_directory


# The Julia writer stores one header line, a 32-byte SHA-256 and the payload.
VERSION = rb'[0-9]+\.[0-9]+\.[0-9]+(?:[-+][a-zA-Z0-9.+-]+)?'
HEADER = re.compile(rb'Ape-X training v1 Julia ' + VERSION + b' Flux ' + VERSION
                    + rb' [A-Za-z0-9._+-]+\n')


def checkpoint_header(path):
    """Check the inner digest even for a file published just before interruption."""
    with path.open('rb') as stream:
        header = stream.readline(256)
        if not HEADER.fullmatch(header):
            raise ValueError(f'invalid training checkpoint header in {path}')
        expected = stream.read(32)
        digest = sha256()
        size = 0
        for block in iter(lambda: stream.read(65536), b''):
            digest.update(block)
            size += len(block)
    if not size or digest.digest() != expected:
        raise ValueError(f'invalid checkpoint payload in {path}')
    return header.decode('ascii').rstrip()


def audit(directory, reference=None):
    # Reuse the supervisor's nonblocking lock on a read-only directory
    # descriptor. Never create a directory, publish a file or invoke Julia.
    with run_directory(directory, resume=True):
        record, saved = read_history(directory, None, allow_complete=True)
        result = directory / 'result.log'
        complete = os.path.lexists(result)
        if complete:
            private_file(result)
        interval = record['interval']
        seen, attempts = {}, []
        observed = replayed = recorded_batches = 0
        history = verified_attempts(directory, record, saved, seen, complete=complete)
        for start, end, rows, recorded in history:
            # A retry can stop before the longest previous uncommitted tail.
            # Count each repeated observation once, even across many retries.
            offset = start * PER_BATCH
            repeated = min(len(rows), observed - offset)
            replayed += repeated
            observed = max(observed, offset + len(rows))
            if recorded:
                recorded_batches = end
            attempts.append(dict(resume_at=offset + 1, updates=len(rows), replayed_updates=repeated,
                                 checkpoint_batch=end, recorded=recorded))

        header = None
        for batch in range(interval, saved + 1, interval):
            current = checkpoint_header(directory / f'checkpoint-{batch}.jls')
            if header is not None and current != header:
                raise ValueError(f'inconsistent training checkpoint header at batch {batch}')
            header = current

        # The same parser compares every row including both final reports.
        # A reference must be complete even when only a prefix can be checked.
        trace_sha256 = None
        if complete:
            _, _, trace_sha256 = read_attempt(result, 0, True, seen)
        comparison = None
        if reference is not None:
            if not stat.S_ISREG(reference.stat().st_mode):
                raise ValueError(f'expected a regular reference trace: {reference}')
            _, _, digest = read_attempt(reference, 0, True, seen.copy())
            comparison = dict(matching_rows=len(seen), sha256=digest)

        return dict(status='complete' if complete else 'interrupted', attempts=attempts,
                    observed_updates=observed, replayed_updates=replayed,
                    checkpoint_batch=saved, checkpoint_count=saved // interval,
                    recorded_checkpoints=recorded_batches // interval, checkpoint_header=header,
                    resume_at=None if complete else saved * PER_BATCH + 1,
                    trace_sha256=trace_sha256, reference=comparison)


def print_report(report):
    print(f"status={report['status']} attempts={len(report['attempts'])} "
          f"observed_updates={report['observed_updates']}/{UPDATES} "
          f"replayed_updates={report['replayed_updates']}")
    for number, attempt in enumerate(report['attempts'], 1):
        print(f"attempt={number}", *(f"{key}={value}" for key, value in attempt.items()))
    print(f"checkpoint_batch={report['checkpoint_batch']} "
          f"recorded_checkpoints={report['recorded_checkpoints']}/{report['checkpoint_count']}")
    if report['checkpoint_header']:
        print(report['checkpoint_header'])
    if report['trace_sha256']:
        print(f"trace_sha256={report['trace_sha256']}")
    else:
        print(f"resume_at={report['resume_at']}")
    reference = report['reference']
    if reference:
        print(f"reference_matching_rows={reference['matching_rows']}/{UPDATES + 2} "
              f"reference_sha256={reference['sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='inactive private run directory (POSIX)')
    parser.add_argument('--reference', type=Path, metavar='TRACE',
                        help='compare all observed rows with a complete reference log')
    parser.add_argument('--require-complete', action='store_true',
                        help='fail unless the supervisor published a valid result.log')
    parser.add_argument('--json', action='store_true', help='write machine-readable output')
    args = parser.parse_args()
    try:
        report = audit(args.directory.absolute(), args.reference)
        if args.require_complete and report['status'] != 'complete':
            report['error'] = 'run is interrupted, a published result.log is required'
    except (OSError, RuntimeError, ValueError) as exc:
        report = dict(status='invalid', error=str(exc))
    report['ok'] = 'error' not in report
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if report['status'] != 'invalid':
            print_report(report)
        if not report['ok']:
            print(f"Ape-X audit failed: {report['error']}", file=sys.stderr)
    return int(not report['ok'])


if __name__ == '__main__':
    sys.exit(main())
