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
_TERMINATION_GRACE_SECONDS = 5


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
        ('transformer_copy', [julia, '--startup-file=no', '--project=dl',
                              'examples/transformer_copy.jl']),
        ('timed_trajectory', [julia, '--startup-file=no', '--project=traj',
                              'benchmarks/timed_trajectory.jl']),
        ('intercept', [julia, '--startup-file=no', '--project=traj', 'benchmarks/intercept.jl']),
        ('ankle', [julia, '--startup-file=no', 'ankle/test/runtests.jl']),
        ('planned_ankle', [julia, '--startup-file=no', '--project=traj', wrap,
                           str(ROOT / 'ankle/test/planned_trajectory.jl')]),
        ('ankle_notebook', [julia, '--startup-file=no', 'ankle/parallel_ankle.jl']),
        ('desktop_visual', [julia, '--startup-file=no', 'desktop_visual/test/runtests.jl']),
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


def run_parallel(rows, out, env, timeout, report, summary, jobs):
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

    def save():
        report['results'] = [results[i] for i in sorted(results)]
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
                suite_env = (dict(env, JULIAFUN_PLOT_DIR=str(out / 'plots' / name))
                             if name in ('astar', 'traj') else env)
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
            save()
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    return 130 if cancelled else int(report['status'] != 'passed')


def run_matrix(rows, out, env, timeout, *, full_run, jobs=1):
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
    report = dict(schema=1, results=[], complete=False, full_run=full_run,
                  selected=[name for name, _ in rows], status='running', simulation=0,
                  excluded=excluded)
    summary = out / 'summary.json'
    atomic_json(summary, report)
    if jobs > 1:
        report['jobs'] = jobs
        return run_parallel(rows, out, env, timeout, report, summary, jobs)
    try:
        for name, command in rows:
            print('starting ' + name, flush=True)
            # Use fresh plot directories so stale tracked images cannot pass
            # file checks or get overwritten by a regression run.
            suite_env = env
            if name in ('astar', 'traj'):
                suite_env = dict(env, JULIAFUN_PLOT_DIR=str(out / 'plots' / name))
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
    parser.add_argument('--only', help='comma-separated affected suites; default: full matrix')
    parser.add_argument('--timeout', type=positive_seconds, default=900,
                        help='per-suite time limit in seconds (default: 900)')
    parser.add_argument('--jobs', type=positive_jobs, default=1,
                        help='maximum concurrent suites (default: 1)')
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
    env = dict(os.environ, JULIA=args.julia,
               JULIA_PKG_OFFLINE='true', JULIA_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', GKSwstype='100')
    return run_matrix(selected, out, env, args.timeout, full_run=len(selected) == len(rows), jobs=args.jobs)


if __name__ == '__main__':
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(main())
