#!/usr/bin/env python3
"""Reproduce a fixed R2D2 training interruption and verify the result on another runner."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

if __package__:
    from .r2d2_run import ROOT
    from .r2d2_transfer import export_run, import_run
else:
    from r2d2_run import ROOT
    from r2d2_transfer import export_run, import_run


def reference():
    lines = (ROOT / 'evidence/rl-r2d2/stream.txt').read_bytes().splitlines(keepends=True)
    first = lines.index(b'network_seed=933 replay_seed=934\n')
    return lines[first:first + 24]


def supervise(directory, julia, *options):
    command = [sys.executable, str(ROOT / 'scripts/r2d2_supervisor.py'), str(directory),
               '--julia', julia, '--max-restarts', '0', '--stall-timeout', '90',
               '--startup-timeout', '900', *options]
    result = subprocess.run(command, capture_output=True)
    sys.stderr.buffer.write(result.stderr)
    return result


def check_attempt(directory, number, start, end, rows):
    progress = (directory / f'attempt-{number}.progress').read_bytes()
    expected = b''.join(f'{i}\n'.encode() for i in range(start, end + 1))
    if progress != expected or (directory / f'attempt-{number}.log').read_bytes() != b''.join(rows):
        raise ValueError(f'unexpected progress or log for attempt {number}')


def prepare(directory, julia):
    directory.mkdir(mode=0o700)
    run = directory / 'run'
    result = supervise(run, julia, '--interval', '5', '--crash-after', '13')
    if (result.returncode != 1 or result.stdout or (run / 'training.log').exists()
            or b'restart limit reached after learner exit 86,' not in result.stderr):
        raise ValueError('expected the demonstration exit after batch 13')
    check_attempt(run, 1, 1, 13, reference()[:14])
    package = directory / 'cue.zip'
    if export_run(run, package) != 10:
        raise ValueError('expected checkpoint 10')
    return sha256(package.read_bytes()).hexdigest()


def check_report(data, expected):
    # Preserve the recorded schedule, policy lags, returns and totals exactly.
    # Different CPU kernels can slightly change the final floating-point values.
    rows = data.splitlines(keepends=True)
    if len(rows) != 24 or rows[:22] != expected[:22]:
        raise ValueError('training rows differ from the recorded cue experiment')
    pattern = re.compile(rb'report_Q_by_cue=\[(\S+) (\S+); (\S+) (\S+)\]\n')
    values = pattern.fullmatch(rows[22])
    baseline = pattern.fullmatch(expected[22])
    score = re.fullmatch(rb'visible=2/2 masked=1/2 report_Q_max_error=(\S+)\n', rows[23])
    if not values or not baseline or not score:
        raise ValueError('missing or unexpected cue evaluation')
    q = [float(value) for value in values.groups()]
    # Same analytical action values and acceptance bound as examples/r2d2.jl.
    truth = (1.405, -0.595, -0.595, 1.405)
    error = max(abs(a - b) for a, b in zip(q, truth))
    # Julia prints this run's maximum error with @printf("%.8g", ...).
    if (not all(map(math.isfinite, q)) or error >= 0.12
            or float(score[1]) != float(format(error, '.8g'))):
        raise ValueError('cue action values or reported maximum error are inconsistent')
    delta = max(abs(a - float(b)) for a, b in zip(q, baseline.groups()))
    return error, delta


def verify(archive, directory, digest, julia):
    if import_run(archive, directory, expected_sha256=digest) != 10:
        raise ValueError('expected checkpoint 10')
    expected = reference()
    check_attempt(directory, 1, 1, 10, expected[:11])
    result = supervise(directory, julia, '--resume')
    if result.returncode:
        raise RuntimeError(f'resumed supervisor exited with status {result.returncode}')
    data = (directory / 'training.log').read_bytes()
    if data != result.stdout:
        raise ValueError('final log and supervisor output differ')
    error, delta = check_report(data, expected)
    check_attempt(directory, 2, 11, 20, data.splitlines(keepends=True)[11:])
    return {'checkpoint': 10, 'resume_at': 11, 'byte_identical': data == b''.join(expected),
            'training_sha256': sha256(data).hexdigest(), 'max_q_error': error,
            'max_q_delta_vs_reference': delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    source = commands.add_parser('prepare', help='create cue.zip and print its SHA-256')
    target = commands.add_parser('verify', help='resume a trusted cue.zip and print a JSON report')
    target.add_argument('archive', type=Path)
    target.add_argument('--sha256', required=True, help='digest from the prepare job')
    for command in (source, target):
        command.add_argument('directory', type=Path, help='new private work directory')
        command.add_argument('--julia', default=os.environ.get('JULIA', 'julia'))
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            print(prepare(args.directory, args.julia))
        else:
            print(json.dumps(verify(args.archive, args.directory, args.sha256, args.julia)))
    except (ValueError, RuntimeError, OSError) as exc:
        print(f'R2D2 handoff stopped: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
