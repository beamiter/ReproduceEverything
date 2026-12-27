"""Offline regression runner contracts; fixture commands do no project work."""

import contextlib
import importlib.util
import io
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / 'check_all.py'
SPEC = importlib.util.spec_from_file_location('check_all', SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def sleeping_process_group(marker, pidfile, *, ignore_term):
    # Use only a POSIX shell and sleep for these subsecond deadlines. The
    # descendant leaves a marker if it survives cleanup. Pass paths as data.
    trap = 'trap "" TERM; ' if ignore_term else ''
    script = trap + '(sleep 1; : > "$1") & echo "$!" > "$2"; exec sleep 60'
    return ['/bin/sh', '-c', script, 'fixture', str(marker), str(pidfile)]


class RunnerFixture(unittest.TestCase):
    def setUp(self):
        # Exercise real input hashing on a small fixture. Process and timeout
        # tests should be independent of local simulators and checkout size.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = pathlib.Path(directory.name)
        (root / 'model.jl').write_text('x = 1\n')
        checkout = patch.object(runner, 'ROOT', root)
        checkout.start()
        self.addCleanup(checkout.stop)


class RunnerTests(RunnerFixture):
    def test_new_module_commands_use_selected_julia(self):
        rows = dict(runner.commands('/selected/julia'))
        for name in ('intercept', 'timed_trajectory', 'position_extrema', 'closest_approach', 'plateau_trajectory',
                     'astar_optimal', 'astar_lookahead', 'free_endpoint', 'free_acceleration', 'transformer_copy', 'gridworld_dqn', 'gridworld_ppo',
                     'rollout_consistency', 'adaptive_flow', 'flow_consistency',
                     'ankle', 'planned_ankle', 'ankle_notebook', 'desktop_visual', 'waterlily', 'motion', 'motion_lab'):
            self.assertEqual(rows[name][0], '/selected/julia')
        self.assertEqual(rows['motion'][2:], [
            '--project=' + str(runner.ROOT / 'motion'),
            str(runner.ROOT / 'scripts/test_entry.jl'),
            str(runner.ROOT / 'motion/test/runtests.jl'),
        ])
        self.assertEqual(pathlib.Path(rows['motion_lab'][-1]), runner.ROOT / 'examples/test_motion_lab.jl')
        self.assertEqual(rows['motion_lab'][2], '--project=' + str(runner.ROOT / 'traj'))
        self.assertEqual(rows['drive_lab'], ['/selected/julia', '--startup-file=no',
                                             '--project=' + str(runner.ROOT / 'core'),
                                             str(runner.ROOT / 'scripts/test_entry.jl'),
                                             str(runner.ROOT / 'examples/test_drive_lab.jl')])
        self.assertEqual(rows['jerk_coordinates'], ['/selected/julia', '--startup-file=no',
                                                    '--project=traj', 'benchmarks/jerk_coordinates.jl'])
        self.assertEqual(rows['planned_ankle'][2], '--project=traj')
        self.assertEqual(pathlib.Path(rows['planned_ankle'][-1]),
                         runner.ROOT / 'ankle/test/planned_trajectory.jl')
        self.assertEqual(rows['transformer_copy'][2:], ['--project=dl', 'examples/transformer_copy.jl'])
        self.assertEqual(rows['gridworld_dqn'][2:], ['--project=rl', 'examples/gridworld_dqn.jl'])
        self.assertEqual(rows['gridworld_replay'], ['/selected/julia', '--startup-file=no',
                                                    '--project=rl', 'examples/gridworld_replay.jl'])
        self.assertEqual(rows['gridworld_stability'], [sys.executable, 'examples/test_gridworld_stability.py'])
        self.assertEqual(rows['gridworld_scale'], [sys.executable, 'examples/test_gridworld_scale.py'])
        for name in ('gridworld_refresh', 'checkpoint_selection', 'gridworld_transfer'):
            self.assertEqual(rows[name], [sys.executable, f'examples/test_{name}.py'])
        self.assertEqual(pathlib.Path(rows['gridworld_picker'][-1]), runner.ROOT/'examples/test_gridworld_picker.jl')
        self.assertEqual(rows['gridworld_budget'], [sys.executable, 'examples/test_gridworld_budget.py',
                                                    '--julia', '/selected/julia'])
        self.assertEqual(rows['motion_replay'], ['/selected/julia', '--startup-file=no',
                                                 '--project=diffusion', 'benchmarks/motion_replay.jl'])
        self.assertEqual(rows['gridworld_ppo'][2:], ['--project=rl', 'examples/gridworld_ppo.jl'])
        self.assertEqual(rows['rollout_consistency'][2:], ['--project=rl', 'benchmarks/rollout_consistency.jl'])
        self.assertEqual(rows['timed_trajectory'][-1], 'benchmarks/timed_trajectory.jl')
        self.assertEqual(rows['closest_approach'][2:], ['--project=traj', 'benchmarks/closest_approach.jl'])
        self.assertEqual(rows['position_extrema'][2:], ['--project=traj', 'benchmarks/position_extrema.jl'])
        self.assertEqual(rows['plateau_trajectory'][2:], ['--project=traj', 'benchmarks/plateau_trajectory.jl'])
        self.assertEqual(rows['flow_consistency'][2:], ['--project=e2e', 'benchmarks/flow_consistency.jl'])
        self.assertEqual(rows['adaptive_flow'][2:], ['--project=diffusion', 'benchmarks/adaptive_flow.jl'])
        self.assertEqual(rows['astar_lookahead'][2:], ['--project=astar', 'benchmarks/astar_lookahead.jl'])
        self.assertEqual(rows['astar_optimal'][2:], ['--project=astar', 'benchmarks/astar_optimal.jl'])
        self.assertEqual(rows['free_acceleration'][2:], ['--project=traj', 'benchmarks/free_acceleration.jl'])
        self.assertEqual(rows['free_endpoint'][2:], ['--project=traj', 'benchmarks/free_endpoint.jl'])
        for name in ('ankle', 'desktop_visual'):
            self.assertEqual(pathlib.Path(rows[name][2]), runner.ROOT / 'scripts/test_entry.jl')
        self.assertEqual(rows['intercept'][-1], 'benchmarks/intercept.jl')
        self.assertIn('--threads=2', rows['waterlily'])
        self.assertIn('Pkg.test(; allow_reresolve=false, julia_args=["--threads=2"])', rows['waterlily'][-1])
        self.assertEqual(rows['waterlily_lifecycle'][0], sys.executable)

    def test_motion_requirements_are_fingerprinted(self):
        for name in ('requirements-export.txt', 'requirements-mujoco.txt'):
            self.assertTrue(runner._source_file('motion/' + name, name))

    def test_robotics_profile_uses_independent_projects_and_counted_entrypoints(self):
        names = ('motion', 'unitree', 'rpl', 'supervisualmimic', 'holosoma', 'mimicnow')
        projects = ('playground', 'pusht', 'act', 'tdmpc2')
        self.assertEqual(runner.PROFILES['policies'], projects + ('policy_audit',))
        self.assertEqual(runner.PROFILES['robotics'], names + ('robotics_lab',) + runner.PROFILES['policies'])
        self.assertIn('policy_audit', runner.PROFILES['portable'])
        self.assertIn('policy_audit', runner._PYTHON_SUITES)
        names += projects
        self.assertIn('robotics_lab', runner.PROFILES['portable'])
        self.assertIn('robotics_lab', runner._PYTHON_SUITES)
        self.assertFalse(set(names) & set(runner.PROFILES['portable']))
        rows = runner.select_commands(runner.commands('/selected/julia'), ','.join(names))
        self.assertEqual([name for name, _ in rows], list(names))
        for name, command in rows:
            self.assertIn(name, runner._JULIA_SUITES)
            self.assertEqual(command[:2], ['/selected/julia', '--startup-file=no'])
            self.assertEqual(command[-3:], ['--project=' + str(runner.ROOT / name),
                                             str(runner.ROOT / 'scripts/test_entry.jl'),
                                             str(runner.ROOT / name / 'test/runtests.jl')])

    def test_robotics_runs_ignore_local_simulators_without_changing_other_children(self):
        keys = ['MIMICNOW_ROOT', 'MIMICNOW_ACTOR', 'MIMICNOW_CLEARANCE', 'MIMICNOW_ORACLE',
                    'MIMICNOW_WORLD', 'HOLOSOMA_ROOT', 'UNITREE_ROOT', 'RPL_ROOT', 'MUJOCO_LIBRARY', 'SVM_ROOT', 'SVM_TRAIN_TEST']
        parent = dict.fromkeys(keys, '1')
        env = dict(os.environ, **parent)
        program = f'import os,json; print(json.dumps({{k:os.environ[k] for k in {keys!r} if k in os.environ}}))'
        names = ['unitree', 'rpl', 'supervisualmimic', 'holosoma', 'mimicnow', 'other']
        rows = [(name, [sys.executable, '-c', program]) for name in names]
        for jobs in (1, 2):
            with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                out = pathlib.Path(directory) / 'run'
                self.assertEqual(runner.run_matrix(rows, out, env, 10, full_run=False, jobs=jobs), 0)
                for name in names:
                    child = json.loads((out / f'{name}.log').read_text())
                    self.assertEqual(child, parent if name == 'other' else {'SVM_ROOT': str(out / 'no-simulator')})
                self.assertFalse((out / 'no-simulator').exists())

    def test_policy_runs_isolate_simulators_without_affecting_direct_tests(self):
        keys = ('ACT_REQUIRE_FULL', 'ACT_VISION_SAMPLES', 'ACT_MUJOCO', 'PLAYGROUND_ROOT',
                'PLAYGROUND_REQUIRE_PHYSICS', 'PUSHT_REQUIRE_FULL', 'TDMPC_REQUIRE_FULL')
        parent = dict.fromkeys(keys, '1')
        parent.update(JULIA_PKG_OFFLINE='true', REPRODUCE_OFFLINE='0')
        for name in ('playground', 'pusht', 'act', 'tdmpc2'):
            child = runner.suite_environment(name, None, parent)
            self.assertEqual(child, dict(JULIA_PKG_OFFLINE='true', REPRODUCE_OFFLINE='1'))
        self.assertEqual(parent['REPRODUCE_OFFLINE'], '0')
        self.assertTrue(set(parent) >= set(keys))

    def test_stability_inputs_include_policies_and_reference(self):
        self.assertTrue(runner._source_file('evidence/rl-r2d2/stream.txt', 'stream.txt'))
        self.assertFalse(runner._source_file('results/stream.txt', 'stream.txt'))
        for mode in ('native', 'controlled'):
            for name in ('summary.csv', 'policy.csv'):
                self.assertTrue(runner._source_file(f'evidence/gridworld-stability/{mode}/{name}', name))
            self.assertTrue(runner._source_file(f'evidence/gridworld-replay/dsw-{mode}.csv', f'dsw-{mode}.csv'))
        self.assertFalse(runner._source_file('results/policy.csv', 'policy.csv'))
        self.assertTrue(runner._source_file('evidence/gridworld-scale/summary.csv', 'summary.csv'))
        self.assertFalse(runner._source_file('results/summary.csv', 'summary.csv'))
        for name in ('results.csv.gz', 'selection.csv.gz', 'guard.csv.gz', 'paired.csv',
                     'guard-counts.csv', 'selection-counts.csv'):
            self.assertTrue(runner._source_file('evidence/gridworld-refresh/' + name, name))
        self.assertTrue(runner._source_file('evidence/gridworld-scale/focus-9622.csv', 'focus-9622.csv'))
        self.assertFalse(runner._source_file('data/results.csv.gz', 'results.csv.gz'))
        for name in ('records.csv.gz','cohorts.csv','4x4-center.f32.gz','8x9-gate.f32.gz'):
            self.assertTrue(runner._source_file('evidence/gridworld-transfer/' + name, name))
        self.assertFalse(runner._source_file('outputs/4x4-center.f32.gz','4x4-center.f32.gz'))
        for name in ('cohorts.csv', 'decisions.csv'):
            self.assertTrue(runner._source_file('evidence/gridworld-budget/' + name, name))
        self.assertFalse(runner._source_file('outputs/cohorts.csv', 'cohorts.csv'))

    def test_motion_release_pins_and_experiment_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for name in ('motion/xla/releases.json', 'motion/xla/train.py', 'motion/runs/venv/simulator.py',
                         'other/runs/experiment.jl'):
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text('sample')
            inputs = runner.source_snapshot(root)['files']
            self.assertEqual(set(inputs), {'motion/xla/releases.json', 'motion/xla/train.py', 'other/runs/experiment.jl'})

    def test_main_preserves_depot_and_passes_selected_julia_to_children(self):
        for depot in (None, '/explicit/depot'):
            with self.subTest(depot=depot), tempfile.TemporaryDirectory() as directory:
                environment = {} if depot is None else {'JULIA_DEPOT_PATH': depot}
                with patch.dict(os.environ, environment, clear=True), \
                        patch.object(runner, 'run_matrix', return_value=0) as matrix:
                    runner.main(['--julia', '/selected/julia', '--only', 'waterlily_lifecycle',
                                 '--output', str(pathlib.Path(directory) / 'run')])
                env = matrix.call_args.args[2]
                self.assertEqual(env.get('JULIA_DEPOT_PATH'), depot)
                self.assertEqual(env['JULIA'], '/selected/julia')
                self.assertEqual(env['JULIA_PKG_OFFLINE'], 'true')
                self.assertFalse(matrix.call_args.kwargs['full_run'])

    def test_subset_exclusions_do_not_claim_unselected_bicycle(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / 'run'
            with contextlib.redirect_stdout(io.StringIO()):
                runner.run_matrix([], out, {}, 1, full_run=False)
            self.assertEqual(json.loads((out / 'summary.json').read_text())['excluded'], {})

    def test_module_plots_are_isolated_per_run_and_suite(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / 'run'
            command = [sys.executable, '-c', 'import os; print(os.getenv("JULIAFUN_PLOT_DIR"))']
            rows = [(name, command) for name in ('astar', 'traj', 'other')]
            with contextlib.redirect_stdout(io.StringIO()):
                code = runner.run_matrix(rows, out, dict(os.environ, JULIAFUN_PLOT_DIR='parent'),
                                         5, full_run=False)
            self.assertEqual(code, 0)
            for name in ('astar', 'traj'):
                self.assertEqual((out / (name + '.log')).read_text().strip(),
                                 str(out / 'plots' / name))
            self.assertEqual((out / 'other.log').read_text().strip(), 'parent')

    def test_list_is_read_only_and_needs_no_julia(self):
        result = subprocess.run([sys.executable, str(SCRIPT), '--list',
                                 '--julia', '/missing/julia'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('full_e2e', result.stdout.splitlines())
        self.assertIn('runner', result.stdout.splitlines())

    def test_portable_profile_previews_actual_matrix_subset(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(runner, 'run_matrix', return_value=0) as matrix:
            out = pathlib.Path(directory) / 'run'
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(runner.main(['--profile', 'portable', '--list']), 0)
            matrix.assert_not_called()
            self.assertEqual(runner.main(['--profile', 'portable', '--output', str(out)]), 0)
            actual = [name for name, _ in matrix.call_args.args[0]]
            self.assertEqual(stdout.getvalue().splitlines(), actual)
            self.assertFalse(matrix.call_args.kwargs['full_run'])
            self.assertTrue({'core', 'drive_lab', 'motion_replay', 'gridworld_stability', 'gridworld_scale',
                             'gridworld_refresh', 'checkpoint_selection', 'gridworld_transfer', 'gridworld_picker',
                             'gridworld_budget', 'jerk_coordinates', 'runner'} <= set(actual))
            self.assertFalse({'python', 'rl', 'gridworld_replay', 'traj', 'astar', 'full_e2e'} & set(actual))

    def test_selection_modes_are_exclusive(self):
        modes = (['--only', 'runner'], ['--profile', 'portable'], ['--retry-from', 'old'])
        for i, first in enumerate(modes):
            for second in modes[:i]:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    runner.main(first + second + ['--list'])
                self.assertEqual(error.exception.code, 2)

    def test_shards_partition_every_profile_in_matrix_order(self):
        rows = runner.commands('/chosen/julia')
        for suites in [rows] + [runner.select_commands(rows, ','.join(p)) for p in runner.PROFILES.values()]:
            for count in range(1, len(suites)+1):
                for index in range(1, count+1):
                    selected, plan = runner.shard_commands(suites, f'{index}/{count}', None)
                    self.assertEqual(selected, suites[index-1::count])
                    self.assertEqual(plan['suites'], [name for name, _ in suites])

    def test_shard_list_matches_post_selection_commands(self):
        args = ['--only', 'inventory,runner,core_example,embedding,core', '--shard', '2/3']
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(runner, 'run_matrix', return_value=0) as matrix:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                runner.main(args + ['--list'])
            matrix.assert_not_called()
            self.assertEqual(stdout.getvalue().splitlines(), ['embedding', 'inventory'])
            runner.main(args + ['--jobs', '4', '--output', str(pathlib.Path(directory) / 'run')])
            self.assertEqual([row[0] for row in matrix.call_args.args[0]], ['embedding', 'inventory'])
            self.assertEqual(matrix.call_args.kwargs['shard']['index'], 2)
            self.assertFalse(matrix.call_args.kwargs['full_run'])

    def test_invalid_shards_are_rejected_before_output(self):
        bad = ('1', '0/2', '1/0', '2/1', '1/3', '1/2/3', ' 1/2', '1.0/2', '-1/2', '1/+2')
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / 'bad'
            for args in [['--shard', spec] for spec in bad] + [['--balance-from', 'prior']]:
                with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as error:
                    runner.main(['--only', 'core,inventory', '--output', str(output)] + args)
                self.assertEqual(error.exception.code, 2)
                self.assertFalse(output.exists())

    def test_invalid_selection_does_not_create_output(self):
        for selection in ('', 'core,', 'unknown', 'core,core'):
            with self.subTest(selection=selection), tempfile.TemporaryDirectory() as directory:
                output = pathlib.Path(directory) / 'result'
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.main(['--only', selection, '--output', str(output)])
                self.assertFalse(output.exists())

    def test_selection_accepts_whitespace_and_preserves_matrix_order(self):
        rows = [('a', ['first']), ('b', ['second'])]
        self.assertEqual(runner.select_commands(rows, ' b , a '), rows)

    def test_invalid_timeout_does_not_create_output(self):
        for timeout in ('0', '-1', 'nan', 'inf'):
            with self.subTest(timeout=timeout), tempfile.TemporaryDirectory() as directory:
                output = pathlib.Path(directory) / 'result'
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.main(['--timeout', timeout, '--output', str(output)])
                self.assertFalse(output.exists())

    def test_fast_e2e_only_changes_the_selected_julia_flags(self):
        normal = dict(runner.commands('julia'))
        fast = dict(runner.commands('julia', fast_e2e=True))
        self.assertEqual([k for k in fast if fast[k] != normal[k]], ['full_e2e'])
        self.assertNotIn('-O0', normal['full_e2e'])
        self.assertEqual(fast['full_e2e'].count('-O0'), 1)
        fast['full_e2e'].remove('-O0')
        self.assertEqual(fast, normal)
        with tempfile.TemporaryDirectory() as folder, patch.object(runner, 'run_matrix', return_value=0) as run:
            runner.main(['--only', 'full_e2e,flow_consistency', '--fast-e2e',
                         '--julia', 'julia', '--output', str(pathlib.Path(folder) / 'run')])
            selected = dict(run.call_args.args[0])
            expected = dict(runner.commands('julia', fast_e2e=True))
            self.assertEqual(selected, {k: expected[k] for k in ('full_e2e', 'flow_consistency')})

    def test_e2e_default_and_explicit_limits_in_both_modes(self):
        for jobs in (1, 2):
            with self.subTest(jobs=jobs), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                rows = [(name, [sys.executable, '-c', 'pass']) for name in ('core', 'full_e2e')]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(runner.run_matrix(rows, root/'default', {}, None,
                                                      full_run=False, jobs=jobs), 0)
                    self.assertEqual(runner.run_matrix(rows, root/'override', {}, 5,
                                                      full_run=False, jobs=jobs), 0)
                default = json.loads((root/'default/summary.json').read_text())
                explicit = json.loads((root/'override/summary.json').read_text())
                self.assertEqual(default['timeout_seconds'], {'core': 900, 'full_e2e': 2400})
                self.assertEqual(explicit['timeout_seconds'], {'core': 5, 'full_e2e': 5})

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory)
            proof = out / 'summary.json'
            proof.write_text('prior failure')
            with self.assertRaises(FileExistsError):
                runner.run_matrix([], out, dict(os.environ), 1, full_run=False)
            self.assertEqual(proof.read_text(), 'prior failure')

    def test_spawn_failure_does_not_skip_later_suites(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / 'run'
            rows = [('missing', ['/no/such/juliafun-test-executable']),
                    ('next', [sys.executable, '-c', 'print("fixture passed")'])]
            with contextlib.redirect_stdout(io.StringIO()):
                code = runner.run_matrix(rows, out, dict(os.environ), 5, full_run=False)
            report = json.loads((out / 'summary.json').read_text())
            self.assertEqual(code, 1)
            self.assertTrue(report['complete'])
            self.assertFalse(report['full_run'])
            self.assertEqual(report['status'], 'failed')
            self.assertEqual([r['status'] for r in report['results']], ['start_error', 'passed'])
            self.assertIn('fixture passed', (out / 'next.log').read_text())

    def test_failed_suite_records_exit_and_continues(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / 'run'
            rows = [('fail', [sys.executable, '-c', 'raise SystemExit(7)']),
                    ('next', [sys.executable, '-c', 'pass'])]
            with contextlib.redirect_stdout(io.StringIO()):
                code = runner.run_matrix(rows, out, dict(os.environ), 5, full_run=True)
            report = json.loads((out / 'summary.json').read_text())
            self.assertEqual(code, 1)
            self.assertTrue(report['full_run'])
            self.assertEqual(report['results'][0]['exit'], 7)
            self.assertEqual(report['results'][1]['status'], 'passed')

    def test_atomic_report_retains_previous_document_on_replace_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / 'summary.json'
            runner.atomic_json(path, {'version': 1})
            with patch.object(runner.os, 'replace', side_effect=OSError('fixture')):
                with self.assertRaises(OSError):
                    runner.atomic_json(path, {'version': 2})
            self.assertEqual(json.loads(path.read_text()), {'version': 1})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_interruption_records_current_suite_and_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / 'run'
            with patch.object(runner.subprocess, 'Popen', side_effect=KeyboardInterrupt), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = runner.run_matrix([('interrupted', ['fixture']), ('next', ['unused'])],
                                         out, dict(os.environ), 5, full_run=False)
            report = json.loads((out / 'summary.json').read_text())
            self.assertEqual(code, 130)
            self.assertFalse(report['complete'])
            self.assertEqual(report['status'], 'interrupted')
            self.assertEqual(len(report['results']), 1)
            self.assertEqual(report['results'][0]['status'], 'interrupted')

    @unittest.skipUnless(os.name == 'posix', 'POSIX process group contract')
    def test_successful_parent_cannot_leave_background_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory)
            marker = out / 'escaped-worker'
            worker = ('import pathlib,time; time.sleep(0.6); '
                      f'pathlib.Path({str(marker)!r}).touch()')
            parent = ('import subprocess,sys; '
                      f'subprocess.Popen([sys.executable, "-c", {worker!r}])')
            result = runner.run_suite('success', [sys.executable, '-c', parent],
                                      out, dict(os.environ), 5)
            self.assertEqual(result['status'], 'passed')
            self.assertEqual(result['exit'], 0)
            time.sleep(0.8)
            self.assertFalse(marker.exists())

    @unittest.skipUnless(os.name == 'posix', 'POSIX signal contract')
    def test_sigterm_during_running_suite_writes_terminal_report(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / 'run'
            ready = pathlib.Path(directory) / 'ready'
            worker = ('import pathlib,time; '
                      f'pathlib.Path({str(ready)!r}).touch(); time.sleep(60)')
            supervisor = (
                f'import sys,pathlib,signal; sys.path.insert(0,{str(SCRIPT.parent)!r}); '
                f'import check_all as r; r.ROOT=pathlib.Path({str(runner.ROOT)!r}); '
                'signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt())); '
                f'raise SystemExit(r.run_matrix([("work",[sys.executable,"-c",{worker!r}])], '
                f'pathlib.Path({str(out)!r}), dict(r.os.environ), 60, full_run=False))'
            )
            child = subprocess.Popen([sys.executable, '-c', supervisor],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                deadline = time.monotonic() + 5
                while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(ready.exists(), 'suite must be running before SIGTERM')
                child.terminate()
                _, stderr = child.communicate(timeout=10)
                self.assertEqual(child.returncode, 130, stderr)
                report = json.loads((out / 'summary.json').read_text())
                self.assertEqual(report['status'], 'interrupted')
                self.assertFalse(report['complete'])
                self.assertEqual(report['results'][0]['status'], 'interrupted')
            finally:
                if child.poll() is None:
                    child.kill()
                    child.communicate(timeout=5)

    @unittest.skipUnless(os.name == 'posix', 'POSIX process group contract')
    def test_timeout_kills_owned_descendant_without_touching_unrelated_process(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory)
            marker = out / 'escaped-worker'
            pidfile = out / 'worker.pid'
            parent = sleeping_process_group(marker, pidfile, ignore_term=True)
            unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                                         start_new_session=True)
            try:
                # Shorten only the TERM grace period; the timeout path is real.
                stop = runner.stop_process
                with patch.object(runner, 'stop_process',
                                  side_effect=lambda child: stop(child, grace_seconds=0.1)):
                    result = runner.run_suite('timeout', parent,
                                              out, dict(os.environ), 0.5)
                self.assertEqual(result['status'], 'timeout')
                self.assertIsNotNone(result['exit'])
                self.assertTrue(pidfile.exists(), 'worker must have started before timeout')
                time.sleep(1.5)
                self.assertFalse(marker.exists(), 'descendant escaped the suite process group')
                self.assertIsNone(unrelated.poll(), 'unrelated process must remain alive')
            finally:
                unrelated.terminate()
                unrelated.wait(timeout=5)
                if pidfile.exists():
                    # Cleanup even if the assertion above exposed a regression.
                    try:
                        os.kill(int(pidfile.read_text()), signal.SIGKILL)
                    except ProcessLookupError:
                        pass


class ParallelRunnerTests(RunnerFixture):
    def test_jobs_validation_and_default(self):
        for jobs in ('0', '-1', '1.5', 'nan', 'inf'):
            with tempfile.TemporaryDirectory() as directory:
                out = pathlib.Path(directory) / 'run'
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.main(['--jobs', jobs, '--output', str(out)])
                self.assertFalse(out.exists())
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(runner, 'run_matrix', return_value=0) as matrix:
            runner.main(['--only', 'runner', '--output', str(pathlib.Path(directory) / 'run')])
            self.assertEqual(matrix.call_args.kwargs['jobs'], 1)
            runner.main(['--jobs', '3', '--only', 'runner',
                         '--output', str(pathlib.Path(directory) / 'parallel')])
            self.assertEqual(matrix.call_args.kwargs['jobs'], 3)

    def test_parallel_empty_and_spawn_interruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for invalid in (0, -1, 1.5):
                with self.assertRaises(ValueError):
                    runner.run_matrix([], root / 'invalid', {}, 1, full_run=False, jobs=invalid)
            self.assertFalse((root / 'invalid').exists())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.run_matrix([], root / 'empty', {}, 1,
                                                  full_run=False, jobs=2), 0)
                with patch.object(runner.subprocess, 'Popen', side_effect=KeyboardInterrupt):
                    code = runner.run_matrix([('first', ['fixture']), ('later', ['unused'])],
                                             root / 'interrupt', {}, 1, full_run=False, jobs=2)
            self.assertEqual(code, 130)
            report = json.loads((root / 'interrupt' / 'summary.json').read_text())
            self.assertEqual([r['status'] for r in report['results']], ['interrupted'])

    def test_real_concurrency_and_ordered_atomic_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            out = root / 'run'
            # Both tasks must be alive together to pass. A sequential runner
            # times out waiting for its peer, regardless of host speed.
            def fixture(own, peer, delay):
                return [sys.executable, '-c',
                        'import pathlib,time; '
                        f'pathlib.Path({str(root / own)!r}).touch(); '
                        f'p=pathlib.Path({str(root / peer)!r}); '
                        '\nwhile not p.exists(): time.sleep(0.01)\n'
                        f'time.sleep({delay})']
            rows = [('first', fixture('one', 'two', 0.3)),
                    ('second', fixture('two', 'one', 0.0)),
                    ('fail', [sys.executable, '-c', 'raise SystemExit(7)']),
                    ('missing', ['/no/such/juliafun-test']),
                    ('last', [sys.executable, '-c', 'pass'])]
            snapshots = []
            real_save = runner.atomic_json
            def save(path, report):
                real_save(path, report)
                snapshots.append(json.loads(path.read_text()))
            with contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(runner, 'atomic_json', side_effect=save):
                code = runner.run_matrix(rows, out, dict(os.environ), 5,
                                         full_run=False, jobs=2)
            report = json.loads((out / 'summary.json').read_text())
            self.assertEqual(code, 1)
            self.assertTrue(report['complete'])
            self.assertEqual([r['suite'] for r in report['results']], [n for n, _ in rows])
            self.assertEqual([r['status'] for r in report['results']],
                             ['passed', 'passed', 'failed', 'start_error', 'passed'])
            self.assertTrue(any(len(s['results']) >= 2 and
                                s['results'][0]['status'] == 'running' and
                                s['results'][1]['status'] == 'passed' for s in snapshots))
            order = {name: i for i, (name, _) in enumerate(rows)}
            for snapshot in snapshots:
                indices = [order[r['suite']] for r in snapshot['results']]
                self.assertEqual(indices, sorted(indices))

    def test_spawn_failures_do_not_hide_an_active_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / 'run'
            missing = '/no/such/juliafun-slow-launch'
            rows = [('slow', [sys.executable, '-c', 'import time; time.sleep(0.25)'])]
            rows += [(f'missing{i}', [missing]) for i in range(12)]
            spawn = runner.subprocess.Popen
            def delayed_spawn(command, **kwargs):
                if command[0] == missing:
                    time.sleep(0.03)
                return spawn(command, **kwargs)
            with contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(runner.subprocess, 'Popen', side_effect=delayed_spawn):
                code = runner.run_matrix(rows, out, dict(os.environ), 0.1,
                                         full_run=False, jobs=2)
            report = json.loads((out / 'summary.json').read_text())
            self.assertEqual(code, 1)
            self.assertEqual(report['results'][0]['status'], 'timeout')
            self.assertTrue(report['complete'])
            self.assertEqual([r['status'] for r in report['results'][1:]],
                             ['start_error'] * 12)

    @unittest.skipUnless(os.name == 'posix', 'POSIX cancellation grace')
    def test_cancellation_uses_one_wall_clock_grace_for_all_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            rows = []
            for i in range(2):
                command = ('import pathlib,signal,time; '
                           'signal.signal(signal.SIGTERM,signal.SIG_IGN); '
                           f'pathlib.Path({str(root / str(i))!r}).touch(); time.sleep(60)')
                rows.append((str(i), [sys.executable, '-c', command]))
            pulse = ('import pathlib,time; '
                     f'root=pathlib.Path({str(root)!r}); '
                     '\nwhile not all((root/str(i)).exists() for i in range(2)): time.sleep(0.01)')
            rows.append(('pulse', [sys.executable, '-c', pulse]))
            write = runner.atomic_json
            cancelled_at = []
            def save(path, report):
                write(path, report)
                if not cancelled_at and all((root / str(i)).exists() for i in range(2)):
                    cancelled_at.append(time.monotonic())
                    os.kill(os.getpid(), signal.SIGTERM)
            # This measures child cleanup. Hash only the fixture tree so
            # rescanning a large network checkout cannot dominate the timer.
            with contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(runner, 'ROOT', root), \
                    patch.object(runner, '_TERMINATION_GRACE_SECONDS', 0.4), \
                    patch.object(runner, 'atomic_json', side_effect=save):
                code = runner.run_matrix(rows, root / 'run', dict(os.environ), 5,
                                         full_run=False, jobs=3)
            self.assertEqual(code, 130)
            self.assertTrue(cancelled_at)
            elapsed = time.monotonic() - cancelled_at[0]
            self.assertLess(elapsed, 0.7, 'each child must share the same 0.4s grace')
            report = json.loads((root / 'run' / 'summary.json').read_text())
            self.assertEqual([r['status'] for r in report['results'][:2]],
                             ['interrupted', 'interrupted'])
            self.assertTrue(all(r['exit'] is not None for r in report['results']))

    @unittest.skipUnless(os.name == 'posix', 'POSIX process groups')
    def test_timeout_parallel_preserves_other_work_and_cleans_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            marker = root / 'escaped'
            pidfile = root / 'worker.pid'
            rows = [('timeout', sleeping_process_group(marker, pidfile, ignore_term=False)),
                    ('ok', ['/bin/sh', '-c', 'exit 0']),
                    ('later', ['/bin/sh', '-c', 'exit 0'])]
            out = root / 'run'
            with contextlib.redirect_stdout(io.StringIO()):
                code = runner.run_matrix(rows, out, dict(os.environ), 0.3,
                                         full_run=False, jobs=2)
            report = json.loads((out / 'summary.json').read_text())
            self.assertEqual(code, 1)
            self.assertTrue(report['complete'])
            self.assertEqual([r['status'] for r in report['results']],
                             ['timeout', 'passed', 'passed'])
            self.assertTrue(pidfile.exists(), 'worker must have started before timeout')
            time.sleep(1.1)
            self.assertFalse(marker.exists())

    @unittest.skipUnless(os.name == 'posix', 'POSIX timeout cleanup')
    def test_slow_timeout_cleanup_does_not_delay_other_deadlines_or_work(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / 'run'
            # Avoid timing Python startup against the 300 ms deadline. Ignored
            # signals survive exec, so only the first sleeper needs SIGKILL.
            rows = [('stubborn', ['/bin/sh', '-c', "trap '' TERM; exec sleep 60"]),
                    ('also_timeout', [sys.executable, '-c', 'import time; time.sleep(0.7)']),
                    ('next', ['/bin/sh', '-c', 'exit 0'])]
            snapshots = []
            write = runner.atomic_json
            def save(path, report):
                write(path, report)
                snapshots.append(json.loads(path.read_text()))
            with contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(runner, 'atomic_json', side_effect=save):
                code = runner.run_matrix(rows, out, dict(os.environ), 0.3,
                                         full_run=False, jobs=2)
            report = json.loads((out / 'summary.json').read_text())
            self.assertEqual(code, 1)
            self.assertEqual([r['status'] for r in report['results']],
                             ['timeout', 'timeout', 'passed'])
            self.assertIsNotNone(report['results'][0]['exit'])
            self.assertTrue(any(len(s['results']) == 3 and
                                s['results'][0]['status'] == 'timeout' and
                                s['results'][0]['exit'] is None and
                                s['results'][2]['status'] == 'passed' for s in snapshots),
                            'later work must finish during the stubborn child cleanup grace period')

    @unittest.skipUnless(os.name == 'posix', 'POSIX signals during timeout cleanup')
    def test_interrupt_during_timeout_grace_keeps_timeout_and_cleans_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            out = root / 'run'
            escaped = root / 'escaped'
            pidfile = root / 'worker.pid'
            rows = [('timeout', sleeping_process_group(escaped, pidfile, ignore_term=True)),
                    ('next', ['/bin/sh', '-c', 'exit 0'])]
            supervisor = (
                f'import sys,pathlib,os; sys.path.insert(0,{str(SCRIPT.parent)!r}); '
                f'import check_all as r; r.ROOT=pathlib.Path({str(runner.ROOT)!r}); original=r.stop_process; '
                'r.stop_process=lambda child, grace_seconds=0.1: '
                'original(child,grace_seconds=min(grace_seconds,0.1)); '
                f'raise SystemExit(r.run_matrix({rows!r}, pathlib.Path({str(out)!r}), '
                'dict(os.environ), 0.3, full_run=False, jobs=2))')
            child = subprocess.Popen([sys.executable, '-c', supervisor],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                deadline = time.monotonic() + 5
                ready = False
                while child.poll() is None and time.monotonic() < deadline:
                    summary = out / 'summary.json'
                    if summary.exists():
                        report = json.loads(summary.read_text())
                        ready = any(r['status'] == 'timeout' and r['exit'] is None
                                    for r in report['results'])
                        if ready:
                            break
                    time.sleep(0.02)
                self.assertTrue(ready, 'must observe live timeout cleanup before interrupting')
                self.assertTrue(pidfile.exists(), 'worker must have started before timeout')
                child.terminate()
                _, stderr = child.communicate(timeout=5)
                self.assertEqual(child.returncode, 130, stderr)
                report = json.loads((out / 'summary.json').read_text())
                self.assertEqual(report['status'], 'interrupted')
                self.assertFalse(report['complete'])
                self.assertEqual(report['results'][0]['status'], 'timeout')
                self.assertIsNotNone(report['results'][0]['exit'])
                time.sleep(1.1)
                self.assertFalse(escaped.exists())
            finally:
                if child.poll() is None:
                    child.kill()
                    child.communicate(timeout=5)

    @unittest.skipUnless(os.name == 'posix', 'POSIX signals and process groups')
    def test_repeated_interrupt_cleans_all_active_groups_and_stops_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            out = root / 'run'
            rows = []
            for i in range(3):
                ready, escaped = root / f'ready{i}', root / f'escaped{i}'
                # Both descendants must be live before cancellation. A survivor
                # may write its marker only after supervisor cleanup returns.
                worker = ('import pathlib,time; '
                          f'gate=pathlib.Path({str(ready)!r}); gate.touch(); end=time.monotonic()+30'
                          '\nwhile gate.exists() and time.monotonic()<end: time.sleep(0.02)\n'
                          f'pathlib.Path({str(escaped)!r}).touch()')
                parent = ('import signal,subprocess,sys,pathlib,time; '
                          'signal.signal(signal.SIGTERM,signal.SIG_IGN); '
                          f'subprocess.Popen([sys.executable,"-c",{worker!r}]); '
                          'time.sleep(60)')
                rows.append((str(i), [sys.executable, '-c', parent]))
            supervisor = (
                f'import sys,pathlib,os; sys.path.insert(0,{str(SCRIPT.parent)!r}); '
                f'import check_all as r; r.ROOT=pathlib.Path({str(runner.ROOT)!r}); original=r.stop_process; '
                'r.stop_process=lambda child, grace_seconds=0.3: '
                'original(child,grace_seconds=min(grace_seconds,0.3)); '
                f'raise SystemExit(r.run_matrix({rows!r}, pathlib.Path({str(out)!r}), '
                'dict(os.environ), 60, full_run=False, jobs=2))')
            child = subprocess.Popen([sys.executable, '-c', supervisor],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                deadline = time.monotonic() + 10
                while (not all((root / f'ready{i}').exists() for i in range(2))
                       and child.poll() is None and time.monotonic() < deadline):
                    time.sleep(0.02)
                self.assertTrue(all((root / f'ready{i}').exists() for i in range(2)))
                child.terminate()
                time.sleep(0.05)
                child.send_signal(signal.SIGINT)
                _, stderr = child.communicate(timeout=10)
                self.assertEqual(child.returncode, 130, stderr)
                report = json.loads((out / 'summary.json').read_text())
                self.assertEqual(report['status'], 'interrupted')
                self.assertFalse(report['complete'])
                self.assertEqual([r['status'] for r in report['results']],
                                 ['interrupted', 'interrupted'])
                self.assertFalse((root / 'ready2').exists())
                for i in range(2):
                    (root / f'ready{i}').unlink()
                time.sleep(1.1)
                self.assertFalse(any(root.glob('escaped*')))
            finally:
                if child.poll() is None:
                    child.kill()
                    child.communicate(timeout=5)


if __name__ == '__main__':
    unittest.main()
