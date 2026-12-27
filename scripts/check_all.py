#!/usr/bin/env python3
"""Run current module suites and CARLA contracts offline, without a simulator."""

import argparse
import hashlib
import heapq
import json
import math
import os
import pathlib
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[1]
_TERMINATION_GRACE_SECONDS = 5
_POLICY_PROJECTS = ('playground', 'pusht', 'act', 'tdmpc2')
_POLICY_TEST_DIRS = tuple(f'{project}/test/' for project in _POLICY_PROJECTS)
_POLICY_SUITES = _POLICY_PROJECTS + ('policy_audit',)
PROFILES = {
    # Stock Julia 1.12.6 and Python's standard library, no package setup.
    'portable': (
        'core', 'embedding', 'diffusion', 'motion_lab', 'drive_lab', 'motion_replay',
        'adaptive_flow', 'astar_optimal', 'astar_lookahead', 'timed_trajectory',
        'position_extrema', 'closest_approach', 'plateau_trajectory', 'free_endpoint',
        'free_acceleration', 'intercept', 'jerk_coordinates', 'ankle', 'planned_ankle',
        'ankle_notebook', 'desktop_visual', 'runner', 'core_example', 'inventory',
        'gridworld_stability', 'gridworld_scale', 'gridworld_refresh', 'checkpoint_selection',
        'gridworld_transfer', 'gridworld_picker', 'gridworld_budget', 'robotics_lab', 'policy_audit',
    ),
    'robotics': ('motion', 'unitree', 'rpl', 'supervisualmimic', 'holosoma', 'mimicnow', 'robotics_lab') + _POLICY_SUITES,
    'policies': _POLICY_SUITES,
}


def commands(julia, *, fast_e2e=False):
    wrap = str(ROOT / 'scripts/test_entry.jl')
    entries = [
        ('core', 'core', 'core/test/runtests.jl'),
        ('astar', 'astar', 'astar/astar_final_test.jl'),
        ('embedding', 'embedding', 'embedding/embedding_final_test.jl'),
        ('diffusion', 'diffusion', 'diffusion/diffusion_final_test.jl'),
        ('traj', 'traj', 'traj/traj_final_test.jl'),
        ('motion_lab', 'traj', 'examples/test_motion_lab.jl'),
        ('drive_lab', 'core', 'examples/test_drive_lab.jl'),
        ('gridworld_picker', 'core', 'examples/test_gridworld_picker.jl'),
        ('rl', 'rl', 'rl/rl_final_test.jl'),
        ('motion', 'motion', 'motion/test/runtests.jl'),
        ('unitree', 'unitree', 'unitree/test/runtests.jl'),
        ('rpl', 'rpl', 'rpl/test/runtests.jl'),
        ('supervisualmimic', 'supervisualmimic', 'supervisualmimic/test/runtests.jl'),
        ('holosoma', 'holosoma', 'holosoma/test/runtests.jl'),
        ('mimicnow', 'mimicnow', 'mimicnow/test/runtests.jl'),
        *((name, name, f'{name}/test/runtests.jl') for name in _POLICY_PROJECTS),
        ('dl', 'dl', 'dl/transformer_final_test.jl'),
        ('exp', 'exp', 'exp/exp_final_test.jl'),
        ('bicycle', 'bicycle', 'bicycle/bicycle_final_test.jl'),
        ('full_e2e', 'e2e', 'e2e/full_tests.jl'),
    ]
    rows = [
        (name, [julia, '--startup-file=no']
         + (['--compiled-modules=existing'] if name == 'bicycle' else [])
         + (['-O0'] if name in ('rpl', 'supervisualmimic') or (name == 'full_e2e' and fast_e2e) else [])
         + (['-O1'] if name in _POLICY_PROJECTS else [])
         + ['--project=' + str(ROOT / project), wrap, str(ROOT / script)])
        for name, project, script in entries
    ]
    rows += [
        ('robotics_lab', [sys.executable, 'examples/test_robotics_lab.py']),
        ('policy_audit', [sys.executable, '-m', 'unittest', 'examples.test_policy_audit',
                          'tdmpc2.validation.test_walking', 'tdmpc2.validation.test_scratch']),
        ('flow_consistency', [julia, '--startup-file=no', '--project=e2e',
                              'benchmarks/flow_consistency.jl']),
        ('adaptive_flow', [julia, '--startup-file=no', '--project=diffusion',
                           'benchmarks/adaptive_flow.jl']),
        ('motion_replay', [julia, '--startup-file=no', '--project=diffusion',
                           'benchmarks/motion_replay.jl']),
        ('astar_optimal', [julia, '--startup-file=no', '--project=astar',
                           'benchmarks/astar_optimal.jl']),
        ('astar_lookahead', [julia, '--startup-file=no', '--project=astar',
                             'benchmarks/astar_lookahead.jl']),
        ('transformer_copy', [julia, '--startup-file=no', '--project=dl',
                              'examples/transformer_copy.jl']),
        ('gridworld_dqn', [julia, '--startup-file=no', '--project=rl',
                           'examples/gridworld_dqn.jl']),
        ('gridworld_replay', [julia, '--startup-file=no', '--project=rl',
                              'examples/gridworld_replay.jl']),
        ('gridworld_stability', [sys.executable, 'examples/test_gridworld_stability.py']),
        ('gridworld_scale', [sys.executable, 'examples/test_gridworld_scale.py']),
        ('gridworld_refresh', [sys.executable, 'examples/test_gridworld_refresh.py']),
        ('checkpoint_selection', [sys.executable, 'examples/test_checkpoint_selection.py']),
        ('gridworld_transfer', [sys.executable, 'examples/test_gridworld_transfer.py']),
        ('gridworld_budget', [sys.executable, 'examples/test_gridworld_budget.py', '--julia', julia]),
        ('gridworld_ppo', [julia, '--startup-file=no', '--project=rl',
                           'examples/gridworld_ppo.jl']),
        ('rollout_consistency', [julia, '--startup-file=no', '--project=rl',
                                 'benchmarks/rollout_consistency.jl']),
        ('timed_trajectory', [julia, '--startup-file=no', '--project=traj',
                              'benchmarks/timed_trajectory.jl']),
        ('position_extrema', [julia, '--startup-file=no', '--project=traj',
                              'benchmarks/position_extrema.jl']),
        ('closest_approach', [julia, '--startup-file=no', '--project=traj',
                              'benchmarks/closest_approach.jl']),
        ('plateau_trajectory', [julia, '--startup-file=no', '--project=traj',
                               'benchmarks/plateau_trajectory.jl']),
        ('free_endpoint', [julia, '--startup-file=no', '--project=traj',
                           'benchmarks/free_endpoint.jl']),
        ('free_acceleration', [julia, '--startup-file=no', '--project=traj',
                              'benchmarks/free_acceleration.jl']),
        ('intercept', [julia, '--startup-file=no', '--project=traj', 'benchmarks/intercept.jl']),
        ('jerk_coordinates', [julia, '--startup-file=no', '--project=traj',
                              'benchmarks/jerk_coordinates.jl']),
        ('ankle', [julia, '--startup-file=no', wrap, str(ROOT / 'ankle/test/runtests.jl')]),
        ('planned_ankle', [julia, '--startup-file=no', '--project=traj', wrap,
                           str(ROOT / 'ankle/test/planned_trajectory.jl')]),
        ('ankle_notebook', [julia, '--startup-file=no', 'ankle/parallel_ankle.jl']),
        ('desktop_visual', [julia, '--startup-file=no', wrap, str(ROOT / 'desktop_visual/test/runtests.jl')]),
        ('waterlily', [julia, '--startup-file=no', '--threads=2', '--project=waterlily',
                       '-e', 'using Pkg; Pkg.test(; allow_reresolve=false, julia_args=["--threads=2"])']),
        ('waterlily_lifecycle', [sys.executable, 'waterlily/test/test_no_consumer.py']),
        ('python', [sys.executable, '-m', 'unittest', 'discover',
                    '-s', 'e2e/carla', '-p', 'test_*.py']),
        ('runner', [sys.executable, '-m', 'unittest', 'discover',
                    '-s', 'scripts/tests', '-p', 'test_*.py']),
        ('core_example', [julia, '--startup-file=no', '--project=core',
                          'examples/core_demo.jl']),
        ('inventory', [julia, '--startup-file=no', '--project=core',
                       'scripts/notebook_inventory.jl', '--check']),
    ]
    return rows


def select_commands(rows, only):
    if only is None:
        return rows
    names = [name.strip() for name in only.split(',')]
    known = {name for name, _ in rows}
    unknown = set(names) - known
    if unknown:
        raise ValueError('unknown or empty suite selection: ' + repr(sorted(unknown)))
    if len(names) != len(set(names)):
        raise ValueError('duplicate suite selection')
    return [row for row in rows if row[0] in names]


def atomic_json(path, value):
    """Readers see a whole previous or current report, even if writing fails."""
    payload = json.dumps(value, indent=2, allow_nan=False) + '\n'
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


# Content identifiers are deliberately independent of checkout paths, Git
# metadata and mtimes so a copied report can be compared to a clean replay.
INPUT_PROFILE = 'juliafun-offline-v1'
_INPUT_EXCLUDES = frozenset(('.git', '.julia', '.upgrade_loop', '.venv', 'depot',
                             '__pycache__', '.cuda-toolkit', 'artifacts'))
_INPUT_FIXTURES = frozenset(('ankle/VALIDATION.json', 'docs/NOTEBOOKS.md', 'motion/xla/releases.json',
                             'playground/assets.tsv', 'tdmpc2/checkpoints.sha256',
                             'playground/results/evaluation.json', 'playground/results/upstream.json',
                             'pusht/results/evaluation.json', 'pusht/results/python.json',
                             'pusht/results/trajectories.zip', 'act/results/handoff/trajectories.zip',
                             'pusht/results/comparison.json', 'act/results/handoff/policy.zip',
                             'act/results/handoff/evaluation.json', 'act/results/handoff/verified.json',
                             'act/results/handoff/generalization.json',
                             'tdmpc2/results/scratch/initial.walk', 'tdmpc2/results/scratch/trained.walk',
                             'tdmpc2/results/scratch/primary.json', 'tdmpc2/results/scratch/fresh.json',
                             'tdmpc2/results/scratch/td/primary.json', 'tdmpc2/results/scratch/td/fresh.json',
                             'tdmpc2/results/scratch/td/rise.json',
                             'tdmpc2/results/scratch/td/gait.tdm', 'tdmpc2/results/scratch/td/selection.json',
                             'unitree/models/g1.pt', 'unitree/models/h1.pt', 'unitree/models/h1_2.pt',
                             'unitree/test/data/reference.zip', 'unitree/test/data/upstream.json',
                             'unitree/examples/commands.json', 'unitree/examples/turns.json',
                             'supervisualmimic/results/balance/gait.json',
                             'supervisualmimic/results/balance/timing.json',
                             'examples/robotics_lab.html', 'unitree/results/turns.json',
                             'supervisualmimic/results/balance/restart-timing.json',
                             'supervisualmimic/results/balance/settled-timing.json',
                             'e2e/carla/baseline_config.json', 'examples/motion_lab.html',
                             'examples/drive_lab.html', 'examples/gridworld_stability.html',
                             'examples/gridworld_scale.html', 'evidence/gridworld-scale/summary.csv',
                             'examples/gridworld_refresh.html', 'evidence/gridworld-scale/focus-9622.csv',
                             'examples/gridworld_transfer.html', 'evidence/gridworld-transfer/records.csv.gz',
                             'evidence/gridworld-transfer/cohorts.csv',
                             'examples/gridworld_budget.html', 'evidence/gridworld-budget/cohorts.csv',
                             'evidence/gridworld-budget/decisions.csv',
                             'evidence/gridworld-refresh/results.csv.gz',
                             'evidence/gridworld-refresh/paired.csv',
                             'evidence/gridworld-refresh/guard.csv.gz',
                             'evidence/gridworld-refresh/guard-counts.csv',
                             'evidence/gridworld-refresh/selection.csv.gz',
                             'evidence/gridworld-refresh/selection-counts.csv',
                             'evidence/drive-lab/manual.csv',
                             'evidence/rl-r2d2/stream.txt', 'evidence/rl-apex/training.txt',
                             'evidence/rl-apex/updates.txt',
                             'evidence/rl-apex/review/boundary.json',
                             'evidence/rl-apex/review/boundary-prefix.json',
                             'evidence/rl-apex/review/stall.json',
                             'evidence/rl-apex/review/stall-prefix.json',
                             'rpl/examples/gamepad.json', 'rpl/test/data/reference.json',
                             'rpl/test/data/sim2sim.zip', 'supervisualmimic/test/onnx_oracle.json',
                             'supervisualmimic/results/balance/stress.json',
                             'supervisualmimic/results/balance/recovery/parameters.json',
                             'supervisualmimic/results/balance/stops/previous-held.json',
                             'evidence/gridworld-replay/dsw-native.csv',
                             'evidence/gridworld-replay/dsw-controlled.csv')) | frozenset(
    f'evidence/gridworld-stability/{mode}/{name}.csv'
    for mode in ('native', 'controlled') for name in ('summary', 'policy')) | frozenset(
    f'evidence/gridworld-transfer/{size}-{layout}.f32.gz'
    for size in ('4x4','5x6','8x9') for layout in ('center','gate')) | frozenset(
    f'rpl/results/stones/crossing/{policy}-{direction}.json'
    for policy in ('teachers', 'holosoma', 'original') for direction in ('forward', 'backward'))


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def input_id(files):
    data = json.dumps([INPUT_PROFILE, files], sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(data.encode('ascii')).hexdigest()


def _source_file(relative, name):
    return (name.endswith(('.jl', '.py', '.xml'))
            or (relative.startswith('mimicnow/data/') and name.endswith(('.npy', '.txt', '.sha256')))
            or (relative.startswith('playground/assets/onnx/') and name.endswith('.onnx'))
            or (relative.startswith(_POLICY_TEST_DIRS)
                and name.endswith(('.json', '.zip')))
            or relative in ('act/src/camera.c', 'tdmpc2/src/bridge.c', 'playground/validation/offsets.c')
            or relative == 'holosoma/test/golden.json'
            or (relative.startswith('holosoma/models/') and name.endswith('.onnx'))
            or relative in _INPUT_FIXTURES
            or name in ('Project.toml', 'JuliaProject.toml')
            or re.fullmatch(r'(?:Julia)?Manifest(?:-v\d+\.\d+)?\.toml', name)
            or (relative.startswith('e2e/carla/scenarios/') and name.endswith('.json'))
            or (relative.startswith(('e2e/carla/', 'motion/', 'mimicnow/scripts/')) and name.startswith('requirements')
                and name.endswith('.txt')))


def _input_directory(parent, name):
    # Match repository_walk.jl. Restrict run and asset exclusions to their package.
    if name in _INPUT_EXCLUDES:
        return False
    if parent == 'motion':
        return name != 'runs'
    if parent == 'playground':
        return name != 'traces'
    if parent == 'playground/assets':
        return name == 'onnx'
    if parent in ('unitree', 'rpl', 'supervisualmimic', 'holosoma', 'mimicnow',
                  'pusht', 'act', 'tdmpc2'):
        return name not in ('assets', 'runs', 'lib')
    return True


def _input_path(relative):
    # This also works for deleted files, which cannot be looked up on disk.
    parts = relative.split('/')
    return (relative.rpartition('/')[0] != 'playground/assets'
            and _source_file(relative, parts[-1])
            and all(_input_directory('/'.join(parts[:i]), part)
                    for i, part in enumerate(parts[:-1])))


def change_plan(revision, profile=None):
    if __package__:
        from . import check_changes
    else:
        import check_changes
    base, paths = check_changes.changed_paths(ROOT, revision)
    files = [path for path in paths if _input_path(path)]
    suites = check_changes.affected_suites(files, commands('julia'), _POLICY_PROJECTS)
    if profile:
        suites = [suite for suite in suites if suite in PROFILES[profile]]
    return dict(base=base, profile=profile, files=files, suites=suites)


def source_snapshot(root):
    def fail(error):
        raise error

    files = {}
    try:
        for directory, children, names in os.walk(root, onerror=fail):
            package = pathlib.Path(directory).relative_to(root).as_posix()
            children[:] = [d for d in children if _input_directory(package, d)]
            if package == 'playground/assets':
                continue
            for name in names:
                path = pathlib.Path(directory) / name
                relative = path.relative_to(root).as_posix()
                if _source_file(relative, name):
                    if path.is_symlink() or not path.is_file():
                        raise OSError('input is not a regular file')
                    files[relative] = file_sha256(path)
    except OSError as error:
        # Fingerprinting must not prevent suites from collecting their logs.
        return dict(profile=INPUT_PROFILE, error=type(error).__name__)
    # A local Julia environment can retain a fallback Manifest.toml
    # alongside the tracked version-specific file. Deduplicate only when
    # the two files in this exact directory have identical bytes.
    duplicates = []
    for name in tuple(files):
        path = pathlib.PurePosixPath(name)
        if re.fullmatch(r'Manifest-v\d+\.\d+\.toml', path.name):
            fallback = str(path.with_name('Manifest.toml'))
            if files.get(fallback) == files[name]:
                duplicates.append(fallback)
                del files[fallback]
    return dict(profile=INPUT_PROFILE, files=files, sha256=input_id(files),
                duplicate_manifests=sorted(duplicates))


def changed_files(first, second):
    return sorted(key for key in first.keys() | second.keys()
                  if first.get(key) != second.get(key))


def valid_suites(names):
    return (isinstance(names, list) and bool(names)
            and all(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_-]+', name)
                    for name in names)
            and len(set(names)) == len(names))


def shard_names(shard):
    """Determine membership from the saved plan, independent of the local checkout."""
    if not isinstance(shard, dict) or not valid_suites(shard.get('suites')):
        raise ValueError('invalid shard plan')
    suites, index, count = shard['suites'], shard.get('index'), shard.get('count')
    if (type(index) is not int or type(count) is not int
            or not 1 <= index <= count <= len(suites)):
        raise ValueError('expected 1 <= shard index <= shard count <= selected suite count')
    if 'seconds' not in shard:
        return suites[index-1::count]

    seconds = shard['seconds']
    if not isinstance(seconds, dict) or set(seconds) != set(suites):
        raise ValueError('shard timings must cover the selected suites')
    for name, value in seconds.items():
        if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
            raise ValueError(f'invalid or missing prior duration for {name}')

    # Longest processing time first. Stable sort breaks equal durations by
    # matrix order, then the heap breaks equal loads by shard index. Exact
    # sums avoid overflow or rounding ties in accumulated durations.
    loads = [(Fraction(0), i) for i in range(1, count+1)]
    selected = set()
    for name in sorted(suites, key=seconds.get, reverse=True):
        load, target = loads[0]
        heapq.heapreplace(loads, (load + Fraction(seconds[name]), target))
        if target == index:
            selected.add(name)
    return [name for name in suites if name in selected]


def history_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--refresh-from', metavar='REPORT', action='append',
                       help='update --balance-from with verified partial timings (repeat for shards)')
    group.add_argument('--sample-from', metavar='REPORT', nargs='+', action='extend',
                       help='combine verified measurements with --balance-from (repeatable)')
    parser.add_argument('--statistic', choices=('median', 'max'),
                        help='per-suite estimate with --sample-from (default: median)')


def shard_commands(rows, spec, balance_from, refresh_from=(), sample_from=(), statistic=None):
    if not re.fullmatch(r'[1-9][0-9]*/[1-9][0-9]*', spec):
        raise ValueError('--shard must be INDEX/COUNT, e.g. 1/3')
    index, count = map(int, spec.split('/'))
    if index > count:
        raise ValueError('shard index must not exceed shard count')
    if not rows:
        # A fully verified retry has no work to partition or time.
        return [], None
    suites = [name for name, _ in rows]
    shard = dict(index=index, count=count, suites=suites)
    if refresh_from or sample_from:
        if balance_from is None:
            flag = '--refresh-from' if refresh_from else '--sample-from'
            raise ValueError(f'{flag} requires --balance-from')
        if __package__:
            from . import check_report
        else:
            import check_report
        history, _, _ = check_report.shard_history(suites, balance_from, refresh_from, sample_from, statistic)
        shard['seconds'] = history['seconds']
    elif balance_from is not None:
        _, prior, results = load_report(balance_from)
        if not prior['complete'] or any(results.get(name, {}).get('status') != 'passed'
                                        for name in suites):
            raise ValueError('--balance-from needs a completed report with each selected suite passing')
        shard['seconds'] = {name: results[name].get('seconds') for name in suites}
    selected = set(shard_names(shard))
    return [row for row in rows if row[0] in selected], shard


def load_report(directory):
    """Read a runner summary. Never use commands or file paths from its payload."""
    path = pathlib.Path(directory)
    if path.is_dir():
        path /= 'summary.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(report, dict) or report.get('schema') != 1:
        raise ValueError(f'{path} is not a version 1 offline report')
    selected, rows = report.get('selected'), report.get('results')
    if (not valid_suites(selected) or not isinstance(rows, list)
            or not isinstance(report.get('complete'), bool)
            or not isinstance(report.get('full_run'), bool)):
        raise ValueError(f'{path} has invalid suite metadata')
    if 'shard' in report and (selected != shard_names(report['shard'])
                              or (report['full_run'] and report['shard']['count'] > 1)):
        raise ValueError(f'{path} does not match its shard plan')
    by_name = {}
    for row in rows:
        name = row.get('suite') if isinstance(row, dict) else None
        if (name not in selected or name in by_name or not isinstance(row.get('status'), str)
                or (row['status'] == 'passed' and
                    (type(row.get('exit')) is not int or row['exit'] != 0))):
            raise ValueError(f'{path} has an inconsistent result for {name!r}')
        by_name[name] = row
    if report['complete'] and len(by_name) != len(selected):
        raise ValueError(f'{path} is marked complete but lacks results')
    return path, report, by_name


def archived_result(path, name, row):
    result = dict(suite=name, status=row.get('status', 'not_run'), exit=row.get('exit'),
                  log=str(path.parent / (name + '.log')))
    if 'log_sha256' in row:
        result['log_sha256'] = row['log_sha256']
    return result


def interrupted_with_pending(report, rows):
    # A snapshot from a still-running supervisor or a hard kill lacks the
    # final evidence checks. Only an orderly interruption can be resumed.
    return (not report['complete'] and report.get('status') == 'interrupted'
            and input_status(report.get('inputs')) == 'stable'
            and any(rows.get(name, {}).get('status') != 'passed'
                    for name in report['selected']))


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def input_status(record):
    if record is None:
        return 'unrecorded'
    if not isinstance(record, dict) or record.get('profile') != INPUT_PROFILE:
        return 'invalid'
    files = record.get('files')
    if record.get('error') or record.get('final_sha256') is None:
        return 'unavailable'
    if (not isinstance(files, dict) or not files or not all(map(_is_digest, files.values()))
            or input_id(files) != record.get('sha256')
            or not _is_digest(record['final_sha256'])):
        return 'invalid'
    changed = record.get('changed', [])
    if not isinstance(changed, list) or not all(isinstance(p, str) for p in changed):
        return 'invalid'
    if record['sha256'] != record['final_sha256']:
        return 'changed'
    return 'invalid' if changed else 'stable'


def record_log(row):
    """Record each log once, as soon as the suite has exited."""
    try:
        row['log_sha256'] = file_sha256(pathlib.Path(row['log']))
    except OSError:
        row['log_sha256'] = None


def log_status(path, row):
    try:
        regular = stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return 'missing' if 'log_sha256' in row else 'unrecorded'
    if not regular:
        return 'invalid'
    if 'log_sha256' not in row:
        return 'unrecorded'
    expected = row['log_sha256']
    if expected is None:
        return 'missing'
    if not _is_digest(expected):
        return 'invalid'
    try:
        actual = file_sha256(path)
    except OSError:
        return 'missing'
    return 'verified' if actual == expected else 'changed'


def finish_report(report):
    start = report['inputs']
    end = source_snapshot(ROOT)
    start['final_sha256'] = end.get('sha256')
    if 'files' in start and 'files' in end:
        start['changed'] = changed_files(start['files'], end['files'])
    for row in report['results']:
        if 'log_sha256' not in row:
            record_log(row)
        row['log_status'] = log_status(pathlib.Path(row['log']), row)
        if row['status'] == 'passed' and row['log_status'] != 'verified':
            row.update(status='log_error', error='log ' + row['log_status'] + ' after exit')
            if report['status'] == 'passed':
                report['status'] = 'failed'
    add_test_counts(report)


_JULIA_TOTALS = re.compile(
    r'JULIAFUN_TEST_TOTALS passed=([0-9]+) failed=0 errors=0 broken=([0-9]+)')
_PYTHON_TOTALS = re.compile(r'Ran ([0-9]+) tests? in [0-9.]+s')
_PYTHON_OK = re.compile(r'OK(?: \((.+)\))?')
_COUNT_FIELDS = ('passed', 'broken', 'skipped', 'expected_failures')
_PYTHON_SUITES = {'python', 'runner', 'robotics_lab', 'policy_audit', 'waterlily_lifecycle', 'gridworld_stability', 'gridworld_scale',
                  'gridworld_refresh', 'checkpoint_selection', 'gridworld_transfer', 'gridworld_budget'}
_JULIA_SUITES = {name for name, command in commands('julia')
                 if str(ROOT / 'scripts/test_entry.jl') in command} | {'waterlily'}


def _python_counts(lines):
    # Test helpers may print CLI errors as part of their own assertions.
    # Only the final complete unittest footer describes the suite.
    previous = current = ''
    for line in lines:
        if line.strip():
            previous, current = current, line.strip()
    ran, ok = _PYTHON_TOTALS.fullmatch(previous), _PYTHON_OK.fullmatch(current)
    if not ran or not ok:
        return None
    extra = {}
    if ok[1]:
        for item in ok[1].split(', '):
            name, _, value = item.partition('=')
            if name not in ('skipped', 'expected failures') or name in extra or not value.isdecimal():
                return None
            extra[name] = int(value)
    passed = int(ran[1]) - sum(extra.values())
    if passed >= 0:
        return passed, 0, extra.get('skipped', 0), extra.get('expected failures', 0)


def _julia_counts(lines, name):
    # Pkg.test() prints a table per top-level testset. Older standalone
    # ankle and SDK runs use the same format. Prefer the wrapper's single
    # machine-readable total to avoid counting nested testsets twice.
    marker = None
    total = 0
    complete = True
    for line in lines:
        if line.startswith('JULIAFUN_TEST_TOTALS'):
            match = _JULIA_TOTALS.fullmatch(line.strip())
            if not match or marker is not None:
                return None
            marker = int(match[1]), int(match[2]), 0, 0
        elif name in ('waterlily', 'ankle', 'desktop_visual') and line.startswith('Test Summary:'):
            if line.split('|')[-1].split() != ['Pass', 'Total', 'Time']:
                complete = False
                continue
            row = next(lines, '').rpartition('|')[-1].split()
            if len(row) < 3 or not row[0].isdecimal() or row[0] != row[1]:
                complete = False
                continue
            total += int(row[0])
    if marker is not None:
        return marker
    if complete and total:
        return total, 0, 0, 0


def add_test_counts(report):
    """Count only successful test suites, separately from example and audit exits."""
    total = dict.fromkeys(_COUNT_FIELDS, 0)
    counted, unavailable, other = [], [], []
    rows = {r['suite']: r for r in report['results']}
    for name in report['selected']:
        row = rows.get(name)
        if row is not None:
            row.pop('test_counts', None)
        if name not in _PYTHON_SUITES and name not in _JULIA_SUITES:
            other.append(name)
            continue
        values = None
        if (row is not None and row['status'] == 'passed' and row['exit'] == 0
                and row.get('log_status') not in ('changed', 'missing', 'invalid')):
            try:
                with open(row['log'], encoding='utf-8', errors='replace') as lines:
                    values = (_python_counts(lines) if name in _PYTHON_SUITES
                              else _julia_counts(lines, name))
            except (OSError, ValueError):
                pass
        if values is None:
            unavailable.append(name)
            continue
        row['test_counts'] = dict(zip(_COUNT_FIELDS, values))
        counted.append(name)
        for field, value in row['test_counts'].items():
            total[field] += value
    report['test_counts'] = dict(total, counted=counted, unavailable=unavailable, other=other)


def retry_commands(rows, directory):
    """Reuse only verified successes for the same checkout, in current matrix order."""
    path, report, results = load_report(directory)
    selected = select_commands(rows, ','.join(report['selected']))
    inputs = report.get('inputs')
    if (input_status(inputs) != 'stable'
            or inputs['sha256'] != source_snapshot(ROOT).get('sha256')
            or not (report['complete'] or interrupted_with_pending(report, results))):
        print('Prior run did not finalize or inputs do not match. Retrying its entire selection.',
              file=sys.stderr)
        return selected
    archived = [archived_result(path, name, results.get(name, {})) for name, _ in selected]
    for row in archived:
        row['log_status'] = log_status(pathlib.Path(row['log']), row)
    checked = dict(selected=report['selected'], results=archived)
    add_test_counts(checked)
    pending = set(checked['test_counts']['unavailable'])
    pending.update(row['suite'] for row in archived
                   if row['status'] != 'passed' or row['log_status'] != 'verified')
    return [row for row in selected if row[0] in pending]


def stop_process(child, grace_seconds=5):
    """Clean up only the session created for this suite, including descendants."""
    if os.name == 'posix':
        # The parent may already have exited while its workers are still alive.
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            pass
        # Also catch workers ignoring SIGTERM after their parent exited.
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
    elif child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def suite_environment(name, out, env):
    if name in ('astar', 'traj'):
        # Never reuse tracked plots or overwrite them during a regression.
        return dict(env, JULIAFUN_PLOT_DIR=str(out / 'plots' / name))
    if name in _POLICY_PROJECTS:
        # Use checked-in fixtures even when the developer also has live backends.
        child = dict(env, REPRODUCE_OFFLINE='1')
        for key in ('PLAYGROUND_ROOT', 'PLAYGROUND_REQUIRE_PHYSICS', 'PUSHT_REQUIRE_FULL',
                    'ACT_REQUIRE_FULL', 'ACT_MUJOCO', 'ACT_VISION_SAMPLES', 'TDMPC_REQUIRE_FULL'):
            child.pop(key, None)
        return child
    if name in ('unitree', 'rpl', 'supervisualmimic', 'holosoma', 'mimicnow'):
        # Direct package tests may opt into local simulation and training.
        # Keep the unified run independent of those assets and shared libraries.
        child = env.copy()
        for key in ('MIMICNOW_ROOT', 'MIMICNOW_ACTOR', 'MIMICNOW_CLEARANCE', 'MIMICNOW_ORACLE',
                    'MIMICNOW_WORLD', 'HOLOSOMA_ROOT', 'UNITREE_ROOT', 'RPL_ROOT', 'MUJOCO_LIBRARY', 'SVM_TRAIN_TEST'):
            child.pop(key, None)
        # Unsetting SVM_ROOT would auto-detect supervisualmimic/assets/model.mjb.
        child['SVM_ROOT'] = str(out / 'no-simulator')
        return child
    return env


def run_suite(name, command, out, env, timeout):
    start = time.monotonic()
    child = None
    result = dict(suite=name, command=command, exit=None, error=None,
                  status='running', seconds=0.0, log=str(out / (name + '.log')))
    try:
        with pathlib.Path(result['log']).open('w') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                     stderr=subprocess.STDOUT,
                                     start_new_session=(os.name == 'posix'))
            result['exit'] = child.wait(timeout=timeout)
            result['status'] = 'passed' if result['exit'] == 0 else 'failed'
    except subprocess.TimeoutExpired:
        result.update(status='timeout', error=f'{timeout:g} second per-suite limit')
    except OSError as error:
        result.update(status='start_error' if child is None else 'error',
                      error=f'{type(error).__name__}: {error}')
    except KeyboardInterrupt:
        result.update(status='interrupted', error='run interrupted')
    finally:
        if child is not None:
            # A successful parent can still leave background workers behind.
            stop_process(child)
            result['exit'] = child.returncode
        result['seconds'] = time.monotonic() - start
    return result


def run_parallel(rows, out, env, limits, report, summary, jobs):
    """Own all children on the main thread, including during cancellation."""
    active = {}
    stopping = {}
    results = {}
    pending = iter(enumerate(rows))
    exhausted = False
    cancelled = False

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    def save(*, final=False):
        report['results'] = [results[i] for i in sorted(results)]
        for index, row in results.items():
            if index not in active and index not in stopping and 'log_sha256' not in row:
                record_log(row)
        if final:
            finish_report(report)
        atomic_json(summary, report)

    handlers = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        handlers[signum] = signal.signal(signum, cancel)
    try:
        while active or stopping or not exhausted:
            while not cancelled and not exhausted and len(active) + len(stopping) < jobs:
                try:
                    index, (name, command) = next(pending)
                except StopIteration:
                    exhausted = True
                    break
                start = time.monotonic()
                result = dict(suite=name, command=command, exit=None, error=None,
                              status='running', seconds=0.0, log=str(out / (name + '.log')))
                results[index] = result
                print('starting ' + name, flush=True)
                suite_env = suite_environment(name, out, env)
                child = None
                try:
                    with pathlib.Path(result['log']).open('w') as log:
                        if cancelled:
                            result.update(status='interrupted', error='run interrupted')
                            break
                        child = subprocess.Popen(command, cwd=ROOT, env=suite_env,
                                                 stdout=log, stderr=subprocess.STDOUT,
                                                 start_new_session=(os.name == 'posix'))
                    active[index] = (child, start)
                except OSError as error:
                    result.update(status='start_error', error=f'{type(error).__name__}: {error}',
                                  seconds=time.monotonic() - start)
                except KeyboardInterrupt:
                    result.update(status='interrupted', error='run interrupted')
                    if child is not None:
                        active[index] = (child, start)
                    cancelled = True
                save()
                # Launch failures do not consume a slot. Return to polling
                # after every attempt so pending failures cannot hide a live
                # suite's deadline while logs and reports are being written.
                break
            if cancelled:
                break
            for index, (child, start) in list(active.items()):
                exit_code = child.poll()
                elapsed = time.monotonic() - start
                timeout = limits[results[index]['suite']]
                if exit_code is None and elapsed < timeout:
                    continue
                result = results[index]
                del active[index]
                if exit_code is None:
                    result.update(status='timeout', error=f'{timeout:g} second per-suite limit',
                                  seconds=elapsed)
                    # Keep polling other suites while this group gets its TERM
                    # grace period. Waiting here could hide their own timeouts.
                    stopping[index] = (child, start, time.monotonic() + _TERMINATION_GRACE_SECONDS)
                    if os.name == 'posix':
                        try:
                            os.killpg(child.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    elif child.poll() is None:
                        child.terminate()
                else:
                    result['status'] = 'passed' if exit_code == 0 else 'failed'
                    stop_process(child, grace_seconds=0)
                    result.update(exit=child.returncode, seconds=time.monotonic() - start)
                    print(result['suite'], result['status'], 'exit', result['exit'], flush=True)
                save()
                if cancelled:
                    break
            for index, (child, start, deadline) in list(stopping.items()):
                if child.poll() is None and time.monotonic() < deadline:
                    continue
                stop_process(child, grace_seconds=0)
                result = results[index]
                result.update(exit=child.returncode, seconds=time.monotonic() - start)
                del stopping[index]
                print(result['suite'], result['status'], 'exit', result['exit'], flush=True)
                save()
                if cancelled:
                    break
            if (active or stopping) and not cancelled:
                time.sleep(0.02)
        if not cancelled:
            report['complete'] = True
            report['status'] = ('passed' if all(r['status'] == 'passed' for r in results.values())
                                else 'failed')
    except KeyboardInterrupt:
        cancelled = True
    finally:
        # Signal every group before waiting on any of them. Signals only set a
        # flag while this owner is running, so repeated interrupts cannot orphan workers.
        owned = dict(active)
        owned.update({index: (child, start) for index, (child, start, _) in stopping.items()})
        cleanup_deadline = time.monotonic() + _TERMINATION_GRACE_SECONDS
        for child, _ in owned.values():
            if os.name == 'posix':
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            elif child.poll() is None:
                child.terminate()
        for index, (child, start) in owned.items():
            deadline = cleanup_deadline
            if index in stopping:
                deadline = min(deadline, stopping[index][2])
            stop_process(child, grace_seconds=max(0, deadline - time.monotonic()))
            result = results[index]
            if result['status'] != 'timeout':
                result.update(status='interrupted', error='run interrupted')
            result.update(exit=child.returncode, seconds=time.monotonic() - start)
        if cancelled:
            report.update(status='interrupted', complete=False)
        try:
            save(final=True)
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    return 130 if cancelled else int(report['status'] != 'passed')


def run_matrix(rows, out, env, timeout, *, full_run, jobs=1, shard=None, changes=None):
    if not isinstance(jobs, int) or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    # Never overwrite earlier evidence, including an empty output directory.
    out.mkdir(parents=True)
    names = {name for name, _ in rows}
    excluded = {}
    if 'bicycle' in names:
        excluded['examples/bicycle_demo.jl'] = (
            'interactive plotting application, not a headless automated test; '
            'numerical bicycle suite included')
    # The full neural and CARLA contracts can take over 30 minutes even
    # with an existing depot. An explicit CLI limit applies to every suite.
    limits = {name: (timeout if timeout is not None else
                     (2400 if name == 'full_e2e' else 900)) for name, _ in rows}
    report = dict(schema=1, results=[], complete=False, full_run=full_run,
                  timeout_seconds=limits,
                  selected=[name for name, _ in rows], status='running', simulation=0,
                  excluded=excluded, inputs=source_snapshot(ROOT),
                  python_version='.'.join(map(str, sys.version_info[:3])))
    if shard is not None:
        report['shard'] = shard
    if changes is not None:
        report['changes'] = changes
    if 'full_e2e' in names:
        report['e2e_settings'] = dict(
            optimization='-O0' if '-O0' in dict(rows)['full_e2e'] else 'default',
            isolated=env.get('JULIAFUN_E2E_ISOLATED') == '1')
    summary = out / 'summary.json'
    atomic_json(summary, report)
    if jobs > 1:
        report['jobs'] = jobs
        return run_parallel(rows, out, env, limits, report, summary, jobs)
    try:
        for name, command in rows:
            print('starting ' + name, flush=True)
            suite_env = suite_environment(name, out, env)
            result = run_suite(name, command, out, suite_env, limits[name])
            record_log(result)
            report['results'].append(result)
            print(name, result['status'], 'exit', result['exit'], 'seconds',
                  round(result['seconds'], 2), flush=True)
            if result['status'] == 'interrupted':
                report['status'] = 'interrupted'
                break
            atomic_json(summary, report)
        else:
            report['complete'] = True
            report['status'] = ('passed' if all(r['status'] == 'passed'
                                               for r in report['results']) else 'failed')
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
    finally:
        finish_report(report)
        atomic_json(summary, report)
    if report['status'] == 'interrupted':
        return 130
    return int(report['status'] != 'passed')


def positive_seconds(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('timeout must be finite and positive')
    return value


def positive_jobs(value):
    try:
        value = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError('jobs must be a positive integer') from None
    if value <= 0:
        raise argparse.ArgumentTypeError('jobs must be a positive integer')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--julia', default=os.environ.get('JULIA') or shutil.which('julia') or 'julia',
                        help='existing Julia executable (default: JULIA or PATH)')
    parser.add_argument('--output', help='new directory for logs and summary.json')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--only', help='comma-separated affected suites; default: full matrix')
    selection.add_argument('--profile', choices=PROFILES,
                           help='portable uses stock Julia 1.12.6, Python standard library and gzip on Linux. '
                                'policies runs four Julia policy suites and their evidence audit. '
                                'robotics also includes the G1 suites and the lab audit')
    selection.add_argument('--retry-from', metavar='REPORT',
                           help='retry unsuccessful or unverified suites from a run directory or summary.json')
    parser.add_argument('--changed-since', metavar='REV',
                        help='select suites affected by local Git changes since REV, optionally within --profile')
    parser.add_argument('--shard', metavar='INDEX/COUNT',
                        help='run one share of the selection, numbered from 1 (default: round robin)')
    parser.add_argument('--balance-from', metavar='REPORT',
                        help='balance --shard using prior successful suite durations from a runner report')
    history_options(parser)
    parser.add_argument('--timeout', type=positive_seconds,
                        help='override every suite limit in seconds (default 900, full_e2e 2400)')
    parser.add_argument('--jobs', type=positive_jobs, default=1,
                        help='maximum concurrent suites (default: 1)')
    parser.add_argument('--fast-e2e', action='store_true',
                        help='use Julia -O0 for full_e2e only, keeping all tests')
    parser.add_argument('--list', action='store_true', help='list suite names without running tests')
    args = parser.parse_args(argv)
    rows = commands(args.julia, fast_e2e=args.fast_e2e)
    shard = changes = None
    if args.changed_since is not None and (args.only is not None or args.retry_from is not None):
        parser.error('--changed-since cannot be used with --only or --retry-from')
    if args.balance_from is not None and args.shard is None:
        parser.error('--balance-from requires --shard')
    if args.refresh_from and args.balance_from is None:
        parser.error('--refresh-from requires --balance-from')
    if args.sample_from and args.balance_from is None:
        parser.error('--sample-from requires --balance-from')
    if args.statistic and not args.sample_from:
        parser.error('--statistic requires --sample-from')
    try:
        if args.retry_from is not None:
            selected = retry_commands(rows, args.retry_from)
        elif args.changed_since is not None:
            changes = change_plan(args.changed_since, args.profile)
            selected = [row for row in rows if row[0] in changes['suites']]
        else:
            only = ','.join(PROFILES[args.profile]) if args.profile else args.only
            selected = select_commands(rows, only)
        if args.shard is not None:
            selected, shard = shard_commands(selected, args.shard, args.balance_from, args.refresh_from,
                                             args.sample_from, args.statistic)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.list:
        for name, _ in selected:
            print(name)
        return 0
    if args.output is None:
        parser.error('--output is required unless --list is used')
    out = pathlib.Path(args.output).resolve()
    if out.exists():
        parser.error('new output required; preserve previous failures')
    if not selected:
        reason = 'No suites need retry.' if changes is None else 'No affected suites in selection.'
        print(reason, 'No output directory created.')
        return 0
    env = dict(os.environ, JULIA=args.julia,
               JULIA_PKG_OFFLINE='true', JULIA_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', GKSwstype='100')
    return run_matrix(selected, out, env, args.timeout, full_run=len(selected) == len(rows),
                      jobs=args.jobs, shard=shard, changes=changes)


if __name__ == '__main__':
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(main())
