#!/usr/bin/env python3
"""Review an Ape-X payout run or a portable trace bundle without loading model state."""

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
    from .apex_bundle import bundle_attempts, read_bundle, write_bundle
    from .apex_run import PER_BATCH, UPDATES, private_file, read_history
    from .apex_supervisor import read_attempt, verified_attempts
    from .r2d2_run import run_directory
else:
    from apex_bundle import bundle_attempts, read_bundle, write_bundle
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


def read_reference(path, seen):
    """Validate a complete reference and retain its checked rows in seen."""
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f'expected a regular reference trace: {path}')
    _, _, digest = read_attempt(path, 0, True, seen)
    return digest


def summarize(history, seen, complete, reference, *, capture=None):
    attempts = []
    observed = replayed = 0
    for start, end, rows, summary, recorded in history:
        # A retry can stop before the longest previous uncommitted tail.
        offset = start * PER_BATCH
        repeated = min(len(rows), observed - offset)
        replayed += repeated
        observed = max(observed, offset + len(rows))
        attempts.append(dict(resume_at=offset + 1, updates=len(rows), replayed_updates=repeated,
                             checkpoint_batch=end, recorded=recorded))
        if capture is not None:
            capture.append(dict(start=start, end=end, recorded=recorded,
                                lines=[row.decode('ascii') for row in rows + summary]))

    # Reconstruct the published bytes from one copy of each checked row.
    trace_sha256 = None
    if complete:
        data = b''.join(seen[i] + b'\n' for i in range(1, UPDATES + 3))
        trace_sha256 = sha256(data).hexdigest()
    comparison = None
    if reference is not None:
        digest = read_reference(reference, seen.copy())
        comparison = dict(matching_rows=len(seen), sha256=digest)
    saved = attempts[-1]['checkpoint_batch']
    return dict(status='complete' if complete else 'interrupted', attempts=attempts,
                observed_updates=observed, replayed_updates=replayed,
                checkpoint_batch=saved, resume_at=None if complete else saved * PER_BATCH + 1,
                trace_sha256=trace_sha256, reference=comparison)


def verified_bundle(path, reference=None, expected_sha256=None):
    """Return the report and checkable rows from the same validated input bytes."""
    review, digest = read_bundle(path, expected_sha256)
    seen = {}
    report = summarize(bundle_attempts(review, seen), seen, review['status'] == 'complete', reference)
    if report['trace_sha256'] != review['trace_sha256']:
        raise ValueError('reconstructed trace differs from the review digest')
    report.update(bundle_sha256=digest, trace_only=True)
    return report, seen, review['interruption']


def audit_bundle(path, reference=None, expected_sha256=None):
    return verified_bundle(path, reference, expected_sha256)[0]


def audit(directory, reference=None, *, export=None, require_complete=False):
    # The supervisor's nonblocking lock uses a read-only directory descriptor.
    with run_directory(directory, resume=True):
        record, saved = read_history(directory, None, allow_complete=True)
        result = directory / 'result.log'
        complete = os.path.lexists(result)
        if complete:
            private_file(result)
        seen = {}
        capture = [] if export is not None else None
        history = verified_attempts(directory, record, saved, seen, complete=complete)
        report = summarize(history, seen, complete, reference, capture=capture)
        if complete:
            read_attempt(result, 0, True, seen)

        interval = record['interval']
        header = None
        for batch in range(interval, saved + 1, interval):
            current = checkpoint_header(directory / f'checkpoint-{batch}.jls')
            if header is not None and current != header:
                raise ValueError(f'inconsistent training checkpoint header at batch {batch}')
            header = current
        recorded = max((a['checkpoint_batch'] for a in report['attempts'] if a['recorded']), default=0)
        report.update(checkpoint_count=saved // interval, recorded_checkpoints=recorded // interval,
                      checkpoint_header=header)
        if export is not None and (complete or not require_complete):
            report['bundle_sha256'] = write_bundle(export, directory, record, capture,
                                                   report['trace_sha256'])
        return report


def print_report(report):
    print(f"status={report['status']} attempts={len(report['attempts'])} "
          f"observed_updates={report['observed_updates']}/{UPDATES} "
          f"replayed_updates={report['replayed_updates']}")
    for number, attempt in enumerate(report['attempts'], 1):
        print(f"attempt={number}", *(f"{key}={value}" for key, value in attempt.items()))
    if report.get('trace_only'):
        print(f"checkpoint_batch={report['checkpoint_batch']} trace_only=true (no checkpoint files)")
    else:
        print(f"checkpoint_batch={report['checkpoint_batch']} "
              f"recorded_checkpoints={report['recorded_checkpoints']}/{report['checkpoint_count']}")
        if report['checkpoint_header']:
            print(report['checkpoint_header'])
    if 'bundle_sha256' in report:
        print(f"bundle_sha256={report['bundle_sha256']}")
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
    parser.add_argument('directory', type=Path, nargs='?', help='inactive private run directory (POSIX)')
    parser.add_argument('--export', type=Path, metavar='FILE', help='save a new trace-only JSON bundle')
    parser.add_argument('--bundle', type=Path, metavar='FILE', help='check an exported JSON bundle')
    parser.add_argument('--sha256', metavar='HEX', help='expected external SHA-256 for --bundle')
    parser.add_argument('--reference', type=Path, metavar='TRACE',
                        help='compare all observed rows with a complete reference log')
    parser.add_argument('--require-complete', action='store_true',
                        help='fail unless the supervisor published a valid result.log')
    parser.add_argument('--json', action='store_true', help='write machine-readable output')
    args = parser.parse_args()
    if (args.directory is None) == (args.bundle is None):
        parser.error('specify either a directory or --bundle FILE')
    if args.export is not None and args.bundle is not None:
        parser.error('--export requires a run directory')
    if args.sha256 is not None and args.bundle is None:
        parser.error('--sha256 requires --bundle')
    try:
        if args.bundle is not None:
            report = audit_bundle(args.bundle, args.reference, args.sha256)
        else:
            report = audit(args.directory.absolute(), args.reference, export=args.export,
                           require_complete=args.require_complete)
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
