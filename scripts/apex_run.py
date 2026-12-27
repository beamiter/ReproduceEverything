"""Local, private attempt history for the fixed Ape-X payout experiment."""

import json
import os
import stat

if __package__:
    from .check_all import file_sha256
    from .r2d2_run import publish, run_identity
else:
    from check_all import file_sha256
    from r2d2_run import publish, run_identity


BATCHES = 16
PER_BATCH = 16
UPDATES = BATCHES * PER_BATCH
FORMAT = 'apex-payout-run-v1'
PAYOUT_FILES = ('examples/apex_dqn.jl', 'examples/apex_resume.jl', 'examples/apex_supervised.jl')


def new_history(interval, crash_after=None, stall_after=None):
    return {'format': FORMAT, 'interval': interval, 'attempts': [],
            'crash_after': crash_after, 'stall_after': stall_after,
            **run_identity(PAYOUT_FILES)}


def save_history(directory, record):
    publish(directory / 'run.json', (json.dumps(record) + '\n').encode())


def private_file(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or (os.name == 'posix' and (
            info.st_uid != os.geteuid() or info.st_mode & 0o077)):
        raise ValueError(f'expected a private regular file: {path}')
    return info


def latest_checkpoint(directory, interval):
    """Only a contiguous sequence of published, private files can advance recovery."""
    paths = set(directory.glob('checkpoint-*.jls'))
    saved = 0
    for batch in range(interval, BATCHES, interval):
        path = directory / f'checkpoint-{batch}.jls'
        if path not in paths:
            break
        if not private_file(path).st_size:
            raise ValueError(f'invalid checkpoint file {path}')
        paths.remove(path)
        saved = batch
    if paths:
        raise ValueError('unexpected checkpoint or gap in checkpoint history')
    return saved


def read_history(directory, interval, *, allow_complete=False):
    """Validate the run identity and attempt boundaries under the directory lock."""
    if not allow_complete and os.path.lexists(directory / 'result.log'):
        raise ValueError('result.log already exists, refusing to resume')
    path = directory / 'run.json'
    private_file(path)
    record = json.loads(path.read_bytes())
    if not isinstance(record, dict) or record.get('format') != FORMAT:
        raise ValueError('unrecognized Ape-X run metadata')
    cadence = record.get('interval')
    if type(cadence) is not int or not 1 <= cadence < BATCHES:
        raise ValueError('invalid interval in run metadata')
    if interval is not None and interval != cadence:
        raise ValueError('interval does not match the original run')
    if record.get('crash_after') is not None and record.get('stall_after') is not None:
        raise ValueError('conflicting interruptions in run metadata')
    for key in ('crash_after', 'stall_after'):
        update = record.get(key)
        if update is not None and (type(update) is not int or not 1 <= update < UPDATES):
            raise ValueError(f'invalid {key} in run metadata')
    if any(record.get(key) != value for key, value in run_identity(PAYOUT_FILES).items()):
        raise ValueError('learner sources, Julia environment or platform differ from the original run')
    attempts = record.get('attempts')
    if not isinstance(attempts, list) or not attempts:
        raise ValueError('missing attempt history')

    saved = latest_checkpoint(directory, cadence)
    previous = 0
    allowed = {f'checkpoint-{i}.jls' for i in range(cadence, saved + 1, cadence)}
    for number, item in enumerate(attempts, 1):
        # Only the last attempt can still be in progress. In that case the
        # checkpoint files determine the boundary, subject to trace checks.
        if (not isinstance(item, dict) or type(item.get('start')) is not int
                or item['start'] != previous):
            raise ValueError(f'invalid start for attempt {number}')
        end = item.get('end', saved if number == len(attempts) else None)
        if type(end) is not int or not previous <= end <= saved or end % cadence:
            raise ValueError(f'invalid checkpoint for attempt {number}')
        previous = end
        allowed.update((f'attempt-{number}.log', f'attempt-{number}.err'))
    if previous != saved:
        raise ValueError('checkpoint files disagree with the last recorded attempt')
    for path in directory.iterdir():
        if path.name.startswith(('checkpoint-', 'attempt-')):
            if path.name not in allowed:
                raise ValueError(f'unexpected run file: {path}')
            private_file(path)
    return record, saved


def finish_attempt(directory, record, number, end, trace_digest):
    """Bind completed attempts to their log bytes and each checkpoint they published."""
    attempts = record['attempts']
    item = attempts[number - 1]
    start, interval = item['start'], record['interval']
    checkpoints = [file_sha256(directory / f'checkpoint-{batch}.jls')
                   for batch in range(start + interval, end + 1, interval)]
    expected = {'start': start, 'end': end, 'trace_sha256': trace_digest,
                'checkpoint_sha256': checkpoints}
    if number == len(attempts) and item == {'start': start}:
        attempts[number - 1] = expected
    elif item != expected:
        raise ValueError(f'attempt {number} log or checkpoint differs from the recorded history')
