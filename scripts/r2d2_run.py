"""Exclusive ownership and the on-disk attempt history of a local cue run."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import stat
import sys
import tempfile


BATCHES = 20
FORMAT = 'r2d2-cue-run-v2'
LOCAL_FORMAT = 'r2d2-cue-run-v1'
ROOT = Path(__file__).resolve().parents[1]
CUE_FILES = ('examples/r2d2.jl', 'examples/r2d2_stream.jl', 'examples/r2d2_resume.jl',
             'examples/r2d2_supervised.jl', 'evidence/rl-r2d2/stream.txt')


def source_digest(experiment_files=CUE_FILES):
    """Identify an experiment and its JuliaFunRL sources independently of checkout location."""
    paths = [ROOT / name for name in experiment_files]
    paths.extend(ROOT / 'shared' / name for name in
                 ('returns.jl', 'policy_terms.jl', 'categorical_projection.jl'))
    paths.extend([ROOT / 'rl/Project.toml', ROOT / 'rl/Manifest-v1.12.toml'])
    paths.extend(p for p in (ROOT / 'rl').glob('*.jl')
                 if not p.name.startswith('test_') and not p.name.endswith('_test.jl'))
    result = sha256()
    for path in sorted(paths):
        result.update(path.relative_to(ROOT).as_posix().encode() + b'\0')
        result.update(sha256(path.read_bytes()).digest())
    return result.hexdigest()


def run_identity(experiment_files=CUE_FILES):
    return {'source_sha256': source_digest(experiment_files),
            'platform': f'{sys.platform}-{platform.machine()}-{sys.byteorder}'}


def new_history(interval):
    return {'format': FORMAT, 'interval': interval, 'attempts': [], **run_identity()}


def attempt_ranges(record, saved):
    """The next attempt's starting point commits this attempt's prefix."""
    attempts = record['attempts']
    for number, item in enumerate(attempts, 1):
        end = attempts[number]['start'] if number < len(attempts) else saved
        yield number, item['start'], end, item['watchdog']


@contextmanager
def run_directory(directory, resume):
    if not resume:
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    if os.name != 'posix':
        if resume:
            raise RuntimeError('resuming a run requires POSIX directory locking')
        yield None
        return

    import fcntl
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError('expected a private run directory owned by the current user')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('run directory is in use') from None
        # Preserve private permissions for the learner's files too, even
        # when the invoking shell normally allows group writes.
        previous = os.umask(0o077)
        try:
            yield fd
        finally:
            os.umask(previous)
    finally:
        # The guard inherits this open file description. Never unlock it
        # explicitly while cleanup may still be running in that process.
        os.close(fd)


def publish(path, data):
    """Publish a whole file with a same-directory rename, even after interruption."""
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as tmp:
            tmp.write(data)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def record_attempt(directory, record, start, watchdog):
    # Reserve the attempt number before creating any of its output files.
    # The next start boundary also commits the preceding attempt's log prefix.
    record['attempts'].append({'start': start, 'watchdog': watchdog})
    publish(directory / 'run.json', (json.dumps(record) + '\n').encode())


def _owned_file(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise ValueError(f'expected a trusted regular file: {path}')
    return info


def latest_checkpoint(directory, interval):
    saved = 0
    for batch in range(interval, BATCHES, interval):
        path = directory / f'checkpoint-{batch}.jls'
        try:
            info = _owned_file(path) if os.name == 'posix' else path.stat()
        except FileNotFoundError:
            continue
        if batch != saved + interval or not info.st_size:
            raise ValueError(f'incomplete checkpoint history at {path}')
        saved = batch
    return saved


def read_history(directory, interval, *, transfer=False):
    """Validate the append-only attempt boundaries before a learner can run."""
    if os.path.lexists(directory / 'training.log'):
        raise ValueError('training.log already exists, refusing to resume')
    path = directory / 'run.json'
    _owned_file(path)
    record = json.loads(path.read_bytes())
    if not isinstance(record, dict) or record.get('format') not in (FORMAT, LOCAL_FORMAT):
        raise ValueError('unrecognized run metadata')
    if record['format'] == LOCAL_FORMAT:
        if transfer:
            raise ValueError('legacy runs have no source identity and can only resume locally')
    else:
        current = run_identity()
        if record.get('source_sha256') != current['source_sha256']:
            raise ValueError('learner sources or Julia environment differ from the original run')
        if record.get('platform') != current['platform']:
            raise ValueError('platform does not match the original run')
    saved_interval = record.get('interval')
    if type(saved_interval) is not int or not 1 <= saved_interval < BATCHES:
        raise ValueError('invalid interval in run metadata')
    if interval is not None and interval != saved_interval:
        raise ValueError('interval does not match the original run')
    attempts = record.get('attempts')
    if not isinstance(attempts, list) or not attempts:
        raise ValueError('missing attempt history')
    saved = latest_checkpoint(directory, saved_interval)
    previous = 0
    allowed = {f'checkpoint-{i}.jls' for i in range(saved_interval, saved + 1, saved_interval)}
    for number, item in enumerate(attempts, 1):
        if not isinstance(item, dict) or type(item.get('watchdog')) is not bool:
            raise ValueError('invalid attempt metadata')
        start = item.get('start')
        if (type(start) is not int or not previous <= start <= saved or start % saved_interval
                or (number == 1 and start != 0)):
            raise ValueError(f'invalid start for attempt {number}')
        previous = start
        allowed.update((f'attempt-{number}.log', f'attempt-{number}.err'))
        if item['watchdog']:
            allowed.add(f'attempt-{number}.progress')
    for path in directory.iterdir():
        if path.name.startswith(('checkpoint-', 'attempt-')):
            if path.name not in allowed:
                raise ValueError(f'unexpected run file: {path}')
            _owned_file(path)
    return record, saved
