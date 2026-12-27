"""Portable review of complete Ape-X trace lines. No checkpoint data or local paths."""

from hashlib import sha256
import json
import os
import stat
import tempfile

if __package__:
    from .apex_run import BATCHES, PER_BATCH, UPDATES
    from .apex_supervisor import check_boundary, check_lines
else:
    from apex_run import BATCHES, PER_BATCH, UPDATES
    from apex_supervisor import check_boundary, check_lines


FORMAT = 'apex-payout-review-v1'
MAX_BYTES = 16 * 1024 * 1024


def _canonical(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('ascii')


def _encode(review):
    return _canonical(dict(review=review, sha256=sha256(_canonical(review)).hexdigest()))


def write_bundle(path, directory, record, attempts, trace_sha256):
    """Publish the verified projection once, outside the private run."""
    parent = path.parent.resolve(strict=True)
    source = directory.resolve(strict=True)
    if parent == source or source in parent.parents:
        raise ValueError('export must be outside the run directory')
    # Only copy known numerical fields. In particular never copy run.json,
    # the raw attempt bytes (possibly a partial line), or file names.
    review = dict(format=FORMAT, interval=record['interval'],
                  interruption=record.get('crash_after') or record.get('stall_after'),
                  attempts=attempts, trace_sha256=trace_sha256,
                  status='complete' if trace_sha256 else 'interrupted')
    data = _encode(review)
    if len(data) > MAX_BYTES:
        raise ValueError('review bundle too large')
    with tempfile.NamedTemporaryFile(dir=parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, parent / path.name)
    return sha256(data).hexdigest()


def read_bundle(path, expected_sha256=None):
    """Verify and parse the same bounded byte string without extracting files."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError('expected a regular review bundle')
    with path.open('rb') as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError('review bundle too large')
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError('bundle SHA-256 differs from the supplied digest')
    document = json.loads(data)
    review = document.get('review') if isinstance(document, dict) else None
    keys = {'format', 'interval', 'interruption', 'attempts', 'trace_sha256', 'status'}
    # Comparing canonical bytes also rejects duplicate keys and extra fields.
    if (not isinstance(review, dict) or set(review) != keys or review['format'] != FORMAT
            or _encode(review) != data):
        raise ValueError('invalid review bundle format or content digest')
    interval, interruption = review['interval'], review['interruption']
    if type(interval) is not int or not 1 <= interval < BATCHES:
        raise ValueError('invalid review checkpoint interval')
    if interruption is not None and (type(interruption) is not int or not 1 <= interruption < UPDATES):
        raise ValueError('invalid review interruption')
    if review['status'] not in ('complete', 'interrupted'):
        raise ValueError('invalid review status')
    if not isinstance(review['attempts'], list) or not review['attempts']:
        raise ValueError('missing review attempts')
    return review, digest


def bundle_attempts(review, seen):
    """Recheck update numbering, replayed rows and publication boundaries."""
    attempts = review['attempts']
    interval = review['interval']
    previous = 0
    for number, item in enumerate(attempts, 1):
        if not isinstance(item, dict) or set(item) != {'start', 'end', 'recorded', 'lines'}:
            raise ValueError(f'invalid review attempt {number}')
        start, end, recorded = item['start'], item['end'], item['recorded']
        final = number == len(attempts) and review['status'] == 'complete'
        if (type(start) is not int or start != previous or type(end) is not int
                or not start <= end < BATCHES or end % interval
                or type(recorded) is not bool or (not recorded and (number != len(attempts) or final))):
            raise ValueError(f'invalid boundary for review attempt {number}')
        lines = item['lines']
        if (not isinstance(lines, list) or len(lines) > UPDATES + 2
                or not all(isinstance(row, str) and row.isascii() for row in lines)
                or sum(len(row) + 1 for row in lines) > 65536):
            raise ValueError(f'invalid trace for review attempt {number}')
        rows, summary = check_lines([row.encode('ascii') for row in lines],
                                    f'review attempt {number}', start, final, seen)
        interruption = review['interruption'] if number == 1 else None
        check_boundary(start, start * PER_BATCH + len(rows), end, interval, interruption)
        previous = end
        yield start, end, rows, summary, recorded
