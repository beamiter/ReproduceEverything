#!/usr/bin/env python3
"""Run current module suites and CARLA contracts offline, without a simulator."""

import argparse
import json
import math
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def commands(julia):
    wrap = str(ROOT / 'scripts/test_entry.jl')
    entries = [
        ('core', 'core', 'core/test/runtests.jl'),
        ('astar', 'astar', 'astar/astar_final_test.jl'),
        ('embedding', 'embedding', 'embedding/embedding_final_test.jl'),
        ('diffusion', 'diffusion', 'diffusion/diffusion_final_test.jl'),
        ('traj', 'traj', 'traj/traj_final_test.jl'),
        ('rl', 'rl', 'rl/rl_final_test.jl'),
        ('dl', 'dl', 'dl/transformer_final_test.jl'),
        ('exp', 'exp', 'exp/exp_final_test.jl'),
        ('bicycle', 'bicycle', 'bicycle/bicycle_final_test.jl'),
        ('full_e2e', 'e2e', 'e2e/full_tests.jl'),
    ]
    rows = [
        (name, [julia, '--startup-file=no']
         + (['--compiled-modules=existing'] if name == 'bicycle' else [])
         + ['--project=' + str(ROOT / project), wrap, str(ROOT / script)])
        for name, project, script in entries
    ]
    rows += [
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


def run_matrix(rows, out, env, timeout, *, full_run):
    # Never overwrite earlier evidence, including an empty output directory.
    out.mkdir(parents=True)
    report = dict(schema=1, results=[], complete=False, full_run=full_run,
                  selected=[name for name, _ in rows], status='running', simulation=0,
                  excluded={'examples/bicycle_demo.jl':
                            'interactive plotting application, not a headless automated test; '
                            'numerical bicycle suite included'})
    summary = out / 'summary.json'
    atomic_json(summary, report)
    try:
        for name, command in rows:
            print('starting ' + name, flush=True)
            suite_env = env
            if name == 'bicycle' and pathlib.Path('/tmp/juliafun-bicycle-depot').is_dir():
                suite_env = dict(env, JULIA_DEPOT_PATH='/tmp/juliafun-bicycle-depot:'
                                 + env['JULIA_DEPOT_PATH'])
            result = run_suite(name, command, out, suite_env, timeout)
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
        atomic_json(summary, report)
    if report['status'] == 'interrupted':
        return 130
    return int(report['status'] != 'passed')


def positive_seconds(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('timeout must be finite and positive')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--julia', default=os.environ.get('JULIA') or shutil.which('julia') or 'julia',
                        help='existing Julia executable (default: JULIA or PATH)')
    parser.add_argument('--output', help='new directory for logs and summary.json')
    parser.add_argument('--only', help='comma-separated affected suites; default: full matrix')
    parser.add_argument('--timeout', type=positive_seconds, default=900,
                        help='per-suite time limit in seconds (default: 900)')
    parser.add_argument('--list', action='store_true', help='list suite names without running tests')
    args = parser.parse_args(argv)
    rows = commands(args.julia)
    try:
        selected = select_commands(rows, args.only)
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        print('\n'.join(name for name, _ in selected))
        return 0
    if args.output is None:
        parser.error('--output is required unless --list is used')
    out = pathlib.Path(args.output).resolve()
    if out.exists():
        parser.error('new output required; preserve previous failures')
    env = dict(os.environ,
               JULIA_DEPOT_PATH=os.environ.get('JULIA_DEPOT_PATH',
                   '/tmp/juliafun-depot' + os.pathsep + str(pathlib.Path.home() / '.julia')),
               JULIA_PKG_OFFLINE='true', JULIA_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', GKSwstype='100')
    return run_matrix(selected, out, env, args.timeout, full_run=len(selected) == len(rows))


if __name__ == '__main__':
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(main())
