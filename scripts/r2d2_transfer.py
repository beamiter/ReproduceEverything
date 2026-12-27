#!/usr/bin/env python3
"""Move a trusted unfinished R2D2 cue run between matching Julia checkouts."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import tempfile

if __package__:
    from .r2d2_archive import MAX_BYTES, read_archive, write_archive
    from .r2d2_run import attempt_ranges, run_directory
    from .r2d2_supervisor import restore
else:
    from r2d2_archive import MAX_BYTES, read_archive, write_archive
    from r2d2_run import attempt_ranges, run_directory
    from r2d2_supervisor import restore


VERSION = rb'[0-9]+\.[0-9]+\.[0-9]+(?:[-+][a-zA-Z0-9.+-]+)?'
HEADER = re.compile(rb'R2D2 cue v1 Julia ' + VERSION + rb' Flux ' + VERSION)


def committed_files(directory):
    """Select only the files needed to reproduce a checkpoint and its log."""
    if (directory / 'run.json').lstat().st_size > MAX_BYTES:
        raise ValueError('run metadata too large')
    record, saved, rows = restore(directory, None, transfer=True)
    if not saved:
        raise ValueError('no published checkpoint to transfer')
    attempts = record['attempts']
    if (set(record) != {'format', 'interval', 'attempts', 'source_sha256', 'platform'}
            or any(set(item) != {'start', 'watchdog'} for item in attempts)):
        raise ValueError('unexpected run metadata')
    files = {'run.json': (json.dumps(record) + '\n').encode()}
    for number, start, end, watched in attempt_ranges(record, saved):
        if start == end:
            continue
        # Row zero is the seed. Only the first committed attempt includes it.
        offset = start + 1 if start else 0
        files[f'attempt-{number}.log'] = b''.join(rows[offset:end + 1])
        if watched:
            files[f'attempt-{number}.progress'] = b''.join(
                f'{i}\n'.encode() for i in range(start + 1, end + 1))

    # Check the Julia envelope without deserializing it. Julia itself checks
    # the exact versions and internal learner state when training resumes.
    previous = None
    remaining = MAX_BYTES - sum(map(len, files.values()))
    for batch in range(record['interval'], saved + 1, record['interval']):
        path = directory / f'checkpoint-{batch}.jls'
        if path.stat().st_size > remaining:
            raise ValueError('R2D2 checkpoints too large')
        data = path.read_bytes()
        header, _, body = data.partition(b'\n')
        if not HEADER.fullmatch(header) or (previous is not None and header != previous):
            raise ValueError(f'invalid or inconsistent Julia checkpoint header in {path.name}')
        if len(body) <= 32 or sha256(body[32:]).digest() != body[:32]:
            raise ValueError(f'damaged checkpoint: {path.name}')
        files[path.name] = data
        previous = header
        remaining -= len(data)
    return files, saved


def export_run(directory, archive):
    with run_directory(directory, resume=True):
        reserved = archive.name == 'training.log' or archive.name.startswith(('attempt-', 'checkpoint-'))
        if reserved and archive.parent.samefile(directory):
            raise ValueError('archive name is reserved for training output')
        files, saved = committed_files(directory)
        write_archive(archive, files)
    return saved


def import_run(archive, directory, *, expected_sha256=None):
    if os.path.lexists(directory):
        raise FileExistsError(f'destination already exists: {directory}')
    files = read_archive(archive, expected_sha256=expected_sha256)
    # Validate a private copy with the same checks used on export. Reject
    # extra rows or files even if the supplied checksums match.
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp)
        with run_directory(stage, resume=True):
            for name, data in files.items():
                with (stage / name).open('xb') as stream:
                    stream.write(data)
            expected, saved = committed_files(stage)
            if files != expected:
                raise ValueError('archive contains data outside the committed run')
            # Reserve an empty destination exclusively before the same-filesystem
            # rename. A concurrent import must never replace an existing run.
            directory.mkdir(mode=0o700)
            try:
                stage.replace(directory)
            except OSError:
                directory.rmdir()
                raise
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog='Only use your own trusted archives. Checksums do not prove origin.')
    commands = parser.add_subparsers(dest='action', required=True)
    export = commands.add_parser('export', help='save an interrupted run in a new ZIP file')
    export.add_argument('directory', type=Path)
    export.add_argument('archive', type=Path)
    load = commands.add_parser('import', help='validate a trusted ZIP and create a new private run')
    load.add_argument('archive', type=Path)
    load.add_argument('directory', type=Path)
    load.add_argument('--sha256', help='check the ZIP against a separately obtained SHA-256 digest')
    args = parser.parse_args()
    try:
        if args.action == 'export':
            saved = export_run(args.directory, args.archive)
        else:
            saved = import_run(args.archive, args.directory, expected_sha256=args.sha256)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f'R2D2 transfer stopped: {exc}', file=sys.stderr)
        return 1
    print(f'{args.action} checkpoint={saved} resume_at={saved + 1}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
