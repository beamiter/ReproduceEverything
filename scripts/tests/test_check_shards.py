"""Exercise the planner as a standalone CLI, using raw runner artifacts."""

import hashlib
import json
import pathlib
import shlex
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1]
TIMES = dict(core=1, astar=5, embedding=7, diffusion=3, traj=6, motion_lab=2)
ONLY = ','.join(reversed(TIMES))
TOTALS = b'JULIAFUN_TEST_TOTALS passed=3 failed=0 errors=0 broken=0\n'


def fixture(directory, times, *, shard=None, jobs=2, source=b'base', log=TOTALS):
    directory.mkdir()
    files = {'test.jl': hashlib.sha256(source).hexdigest()}
    profile = 'juliafun-offline-v1'
    digest = hashlib.sha256(json.dumps([profile, files], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    inputs = dict(profile=profile, files=files, sha256=digest, final_sha256=digest)
    rows = []
    for name, seconds in times.items():
        (directory / (name + '.log')).write_bytes(log)
        rows.append(dict(suite=name, exit=0, status='passed', seconds=seconds,
                         log_sha256=hashlib.sha256(log).hexdigest()))
    report = dict(schema=1, full_run=False, complete=True, results=rows, selected=list(times),
                  inputs=inputs, python_version='3.12.1')
    if jobs != 1:
        report['jobs'] = jobs
    if shard:
        report['shard'] = shard
    path = directory / 'summary.json'
    path.write_text(json.dumps(report))
    return path


class ShardTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = pathlib.Path(work.name)
        self.history = fixture(self.root / 'history', TIMES)
        self.args = ['--only', ONLY, '--count', '2', '--jobs', '2', '--balance-from', self.history]

    def cli(self, *args, script='check_shards.py', code=0):
        process = subprocess.run([sys.executable, SCRIPTS / script, *args], cwd=self.root,
                                 capture_output=True, text=True)
        self.assertEqual(process.returncode, code, process.stdout + process.stderr)
        if code:
            self.assertFalse(process.stdout)
            self.assertNotIn('Traceback', process.stderr)
            return process.stderr
        return process.stdout

    def parts(self, balanced=True, **kwargs):
        plan = dict(count=2, suites=list(TIMES))
        if balanced:
            plan['seconds'] = TIMES
        parts = []
        for index in (1, 2):
            names = (('embedding', 'diffusion', 'motion_lab') if index == 1 else ('core', 'astar', 'traj'))
            if not balanced:
                names = list(TIMES)[index-1::2]
            measured = dict(TIMES, motion_lab=20, astar=6)
            parts.append(fixture(self.root / str(index), {n: measured[n] for n in names},
                                 shard=dict(plan, index=index), **kwargs))
        return parts

    def test_profile_membership_matches_runner_with_ties(self):
        args = ['--profile', 'portable']
        names = self.cli(*args, '--list', script='check_all.py').splitlines()
        path = fixture(self.root / 'profile', {n: i % 4 + 1 for i, n in enumerate(reversed(names))})
        plan = json.loads(self.cli(*args, '--balance-from', path.parent, '--count', '3', '--json'))
        self.assertEqual(plan['suites'], names)
        for key, strategy in plan['plans'].items():
            options = ['--balance-from', path] if key == 'balanced' else []
            for row in strategy['shards']:
                output = self.cli(*args, *options, '--shard', f"{row['index']}/3", '--list', script='check_all.py')
                self.assertEqual(row['suites'], output.splitlines())
                self.assertEqual(row['estimated_seconds'], row['sum_seconds'])

    def test_concurrent_order_can_reverse_the_preference_for_equal_loads(self):
        path = fixture(self.root / 'other', dict(zip(TIMES, [1, 1, 1, 3, 2, 2])), jobs=1)
        args = self.args[:-1] + [path]
        result = json.loads(self.cli(*args, '--json'))
        self.assertEqual(result['history']['jobs'], 1)
        self.assertIn('Historical concurrency differs', self.cli(*args))
        plain, balanced = result['plans']['round_robin'], result['plans']['balanced']
        self.assertEqual([s['sum_seconds'] for s in plain['shards']], [4, 6])
        self.assertEqual(plain['peak_seconds'], 3)
        self.assertEqual(plain['imbalance_percent'], 0)
        self.assertEqual([s['sum_seconds'] for s in balanced['shards']], [5, 5])
        self.assertEqual(balanced['peak_seconds'], 4)
        self.assertAlmostEqual(balanced['imbalance_percent'], 100 / 7)

    def test_replay_uses_original_assignment_and_context(self):
        first, second = self.parts(source=b'new', log=TOTALS.replace(b'passed=3', b'passed=4'))
        args = [*self.args, '--actual', second.parent, first]
        result = json.loads(self.cli(*args, '--json'))
        self.assertTrue(result['history']['verified'])
        actual = result['actual']
        self.assertEqual(actual['strategy'], 'balanced')
        self.assertEqual(actual['peak_seconds'], 23)
        self.assertEqual(actual['peak_delta_seconds'], 16)
        self.assertEqual([r['delta_seconds'] for r in actual['shards']], [16, 0])
        self.assertEqual(actual['measurements']['motion_lab'],
                         dict(seconds=20, delta_seconds=18, notes=['inputs', 'counts']))
        self.assertIn('Verified balanced replay', self.cli(*args))
        self.assertIn('matching inputs', self.cli(*args, '--current', code=2))

    def test_round_robin_and_missing_historical_logs(self):
        parts = self.parts(False)
        args = [*self.args, '--actual', *parts]
        result = json.loads(self.cli(*args, '--json'))
        self.assertEqual(result['actual']['strategy'], 'round_robin')
        self.assertEqual(result['actual']['peak_seconds'], 23)
        (self.history.parent / 'core.log').unlink()
        self.assertFalse(json.loads(self.cli(*self.args, '--json'))['history']['verified'])
        self.assertIn('unverified evidence', self.cli(*args, code=2))

    def test_reject_foreign_or_incomplete_assignments(self):
        first, second = self.parts()
        for parts in ([first], [first, first], [first, second, self.history]):
            self.assertIn('one report per shard', self.cli(*self.args, '--actual', *parts, code=2))
        for path in [first, second]:
            # The resulting membership is unchanged. Assignment inputs still differ.
            data = json.loads(path.read_text())
            data['shard']['seconds']['core'] = 1.1
            path.write_text(json.dumps(data))
        self.assertIn('historical times', self.cli(*self.args, '--actual', first, second, code=2))

    def test_reject_bad_evidence_missing_times_or_wrong_workers(self):
        first, second = self.parts()
        args = [*self.args, '--actual', first, second]
        raw = json.loads(first.read_text())
        for key, value, expected in (('jobs', 1, 'concurrency'), ('complete', False, 'completed')):
            first.write_text(json.dumps(dict(raw, **{key: value})))
            self.assertIn(expected, self.cli(*args, code=2))
        raw['results'][0]['seconds'] = 0
        first.write_text(json.dumps(raw))
        self.assertIn('missing time', self.cli(*args, code=2))
        (second.parent / 'core.log').write_bytes(b'edited')
        self.assertIn('verified logs', self.cli(*args, code=2))

    def test_missing_assertions_prevent_replay(self):
        parts = self.parts(log=b'no counts')
        self.assertIn('missing counts', self.cli(*self.args, '--actual', *parts, code=2))

    def test_budget_prefers_fewest_shards_then_fastest_and_freezes_commands(self):
        history = self.history.parent.rename(self.root / "prior 'results'")
        destination = self.root / 'new results & logs'
        args = ['--only', ONLY, '--max-count', '8', '--target-seconds', '14',
                '--balance-from', history, '--output-root', destination]
        report = json.loads(self.cli(*args, '--json'))
        budget = report['budget']
        # Both strategies meet the deadline at count 2; count 3 is faster but larger.
        self.assertEqual(report['count'], 2)
        self.assertEqual(budget['recommendation'],
                         dict(count=2, strategy='balanced', peak_seconds=12, meets_target=True))
        self.assertEqual([row['peak_seconds'] for row in budget['candidates']],
                         [24, 24, 14, 12, 11, 8, 7, 7, 7, 7, 7, 7])
        self.assertEqual(budget['bottleneck_shards'], [1, 2])
        self.assertIsNone(budget['constraint'])
        commands = budget['commands']
        self.assertEqual(len(commands), 2)
        for command, shard in zip(commands, report['plans']['balanced']['shards']):
            self.assertEqual(command[:4], ['python3', 'scripts/check_all.py', '--only', ','.join(TIMES)])
            self.assertEqual(command[-1], str(destination / f"part-{shard['index']}"))
            self.assertEqual(self.cli(*command[2:], '--list', script='check_all.py').splitlines(), shard['suites'])
        lines = self.cli(*args).splitlines()
        self.assertEqual([shlex.split(line) for line in lines if line.startswith('python3 ')],
                         commands + [budget['verify_command']])
        self.assertFalse(destination.exists())

    def test_relative_paths_from_outside_the_repository(self):
        budget = json.loads(self.cli('--only', ONLY, '--max-count', '2',
                                     '--balance-from', 'history', '--output-root', 'new logs',
                                     '--json'))['budget']
        self.assertEqual(budget['recommendation']['strategy'], 'balanced')
        for command in budget['commands'] + [budget['verify_command']]:
            self.assertEqual(command[command.index('--balance-from') + 1], str(self.root / 'history'))
        for index, command in enumerate(budget['commands'], 1):
            destination = str(self.root / 'new logs' / f'part-{index}')
            self.assertEqual(command[-1], destination)
            self.assertIn(destination, budget['verify_command'])

    def test_fastest_budget_ties_retry_and_generated_replay(self):
        args = ['--retry-from', self.history, '--jobs', '2', '--max-count', '5',
                '--balance-from', self.history, '--output-root', self.root]
        budget = json.loads(self.cli(*args, '--json'))['budget']
        self.assertEqual(budget['recommendation'],
                         dict(count=2, strategy='round_robin', peak_seconds=7, meets_target=None))
        for command in budget['commands']:
            self.assertNotIn('--balance-from', command)
            self.assertNotIn('--retry-from', command)
        first, second = self.parts(False)
        for index, path in enumerate([first, second], 1):
            path.parent.rename(self.root / f'part-{index}')
        verify = budget['verify_command']
        self.assertEqual(verify[-1], '--current')
        # Synthetic inputs do not match this checkout. Replay archived inputs instead.
        replay = json.loads(self.cli(*verify[2:-1], '--json'))
        self.assertEqual(replay['actual']['strategy'], 'round_robin')
        self.assertNotIn('budget', replay)

    def test_unreachable_budget_explains_the_limiting_resource(self):
        args = ['--only', ONLY, '--balance-from', self.history]
        for limit, target, factor, lower, fastest in [(2, 11, 'total_work', 12, 12),
                                                      (4, 6, 'longest_suite', 7, 7)]:
            options = [*args, '--max-count', str(limit), '--target-seconds', str(target)]
            budget = json.loads(self.cli(*options, '--json'))['budget']
            self.assertFalse(budget['recommendation']['meets_target'])
            self.assertEqual(budget['recommendation']['peak_seconds'], fastest)
            self.assertEqual(budget['constraint'], factor)
            self.assertEqual(budget['lower_bound_seconds'], lower)
            self.assertEqual(budget['longest_suite'], 'embedding')
            self.assertIn('unreachable in model', self.cli(*options))
        tied = json.loads(self.cli(*args, '--max-count', '6', '--target-seconds', '7', '--json'))
        self.assertEqual(tied['budget']['recommendation'],
                         dict(count=4, strategy='round_robin', peak_seconds=7, meets_target=True))

    def test_indivisible_assignments_can_miss_the_theoretical_lower_bound(self):
        history = fixture(self.root / 'uneven', dict(zip(TIMES, [1, 1, 1, 5, 5, 5])))
        result = json.loads(self.cli('--only', ONLY, '--balance-from', history, '--max-count', '2',
                                     '--target-seconds', '9', '--json'))
        budget = result['budget']
        self.assertEqual(budget['lower_bound_seconds'], 9)
        self.assertEqual(budget['recommendation']['peak_seconds'], 10)
        self.assertEqual(budget['constraint'], 'assignment')

    def test_reject_ambiguous_or_nonfinite_budgets(self):
        args = ['--only', ONLY, '--balance-from', self.history]
        for invalid in (['--count', '1', '--max-count', '2'], ['--max-count', '0'],
                        ['--count', '1', '--target-seconds', '9'], ['--count', '2', '--output-root', 'parts'],
                        ['--max-count', '2', '--actual', self.history]):
            self.cli(*args, *invalid, code=2)
        for value in ('0', '-1', 'inf', 'nan'):
            self.cli(*args, '--max-count', '2', '--target-seconds', value, code=2)

    def test_two_partial_refresh_shards_change_budget_commands_and_replay(self):
        selection = dict(suites=['core', 'astar', 'embedding'], count=3)
        settings = dict(source=b'new', jobs=1, log=TOTALS.replace(b'passed=3', b'passed=4'))
        first = fixture(self.root / 'part 1', {'core': 9}, shard=dict(selection, index=1), **settings)
        second = fixture(self.root / 'part 2', {'astar': 8}, shard=dict(selection, index=2), **settings)
        # A third fresh shard is optional. Its suite keeps the verified baseline time.
        args = ['--only', ONLY, '--max-count', '3', '--target-seconds', '18', '--output-root', self.root,
                '--balance-from', self.history, '--refresh-from', 'part 1', '--refresh-from', second]
        plan = json.loads(self.cli(*args, '--json'))
        history, budget = plan['history'], plan['budget']
        times = dict(TIMES, core=9, astar=8)
        self.assertEqual(history['seconds'], times)
        self.assertIsNone(history['jobs'])
        self.assertTrue(history['verified'])
        updates = history['refresh']['updates']
        self.assertEqual(history['refresh']['baseline_jobs'], 2)
        self.assertEqual(history['refresh']['input_sha256'], json.loads(first.read_text())['inputs']['sha256'])
        self.assertNotEqual(history['refresh']['input_sha256'], history['refresh']['baseline_input_sha256'])
        self.assertEqual(updates['core'], dict(source=1, jobs=1, prior_seconds=1, seconds=9,
                                               delta_seconds=8, notes=['inputs', 'counts', 'jobs']))
        self.assertEqual(updates['astar']['source'], 2)
        self.assertIn('Updated 2 suite times, kept 4', self.cli(*args))
        self.assertEqual(budget['recommendation'],
                         dict(count=2, strategy='balanced', peak_seconds=18, meets_target=True))
        measured = dict(times, core=10)
        for i, command in enumerate(budget['commands'], 1):
            self.assertEqual(command.count('--refresh-from'), 2)
            self.assertIn(str(first.parent), command)
            names = self.cli(*command[2:], '--list', script='check_all.py').splitlines()
            self.assertEqual(names, plan['plans']['balanced']['shards'][i-1]['suites'])
            shard = dict(count=2, index=i, suites=list(times), seconds=times)
            fixture(self.root / f'part-{i}', {n: measured[n] for n in names}, shard=shard, **settings)
        verify = budget['verify_command'][2:-1]  # Synthetic checkout, omit --current.
        replay = json.loads(self.cli(*verify, '--json'))['actual']
        self.assertEqual(replay['measurements']['core'], dict(seconds=10, delta_seconds=1, notes=[]))
        self.assertEqual(replay['measurements']['traj']['notes'], ['inputs', 'counts', 'jobs'])
        self.assertEqual(replay['peak_delta_seconds'], 1)
        raw = json.loads(first.read_text())
        raw['results'][0]['seconds'] = 9.01
        first.write_text(json.dumps(raw))
        self.assertIn('historical times', self.cli(*verify, code=2))

    def test_round_robin_refresh_only_needed_for_forecast_and_replay(self):
        fresh = fixture(self.root / 'fresh', {'core': 2, 'inventory': 99})
        result = json.loads(self.cli('--only', 'core', '--max-count', '1', '--balance-from', self.history,
                                     '--refresh-from', fresh, '--json'))
        self.assertEqual(result['history']['refresh']['ignored'], ['inventory'])
        self.assertEqual(result['history']['seconds'], {'core': 2})
        self.assertNotIn('--refresh-from', result['budget']['commands'][0])
        self.assertIn('--refresh-from', result['budget']['verify_command'])

    def test_combine_partial_samples_by_suite_in_any_order(self):
        first = fixture(self.root / 'alt', dict(core=9, astar=8, embedding=3), jobs=1,
                        source=b'new', log=TOTALS.replace(b'passed=3', b'passed=4'))
        second = fixture(self.root / 'third', dict(core=5))
        args = [*self.args, '--sample-from', first, '--sample-from', second]
        result = json.loads(self.cli(*args, '--json'))
        h = result['history']
        self.assertIsNone(h['jobs'])
        self.assertTrue(h['verified'])
        self.assertEqual(h['seconds'], dict(TIMES, core=5, astar=6.5, embedding=5))
        samples = h['samples']
        self.assertEqual((samples['statistic'], samples['multiple']), ('median', 3))
        self.assertEqual(samples['sources'][1]['input_sha256'], json.loads(first.read_text())['inputs']['sha256'])
        row = samples['suites']['core']
        self.assertEqual([row[k] for k in ('count', 'min_seconds', 'median_seconds', 'max_seconds', 'spread_seconds')],
                         [3, 1, 5, 9, 8])
        self.assertEqual([o['seconds'] for o in row['observations']], [1, 9, 5])
        self.assertEqual(row['observations'][1]['notes'], ['inputs', 'counts', 'jobs'])
        self.assertEqual(samples['suites']['traj']['count'], 1)
        self.assertIn('Multiple observations: 3/6', self.cli(*args))
        reversed_plan = json.loads(self.cli(*self.args, '--sample-from', second, first,
                                            '--statistic', 'median', '--json'))
        self.assertEqual(result['plans'], reversed_plan['plans'])

    def test_round_robin_keeps_samples_only_for_planning_and_replay(self):
        sample = fixture(self.root / 'extra', dict(core=5))
        args = ['--only', 'core', '--balance-from', self.history, '--sample-from', sample, '--max-count', '1']
        budget = json.loads(self.cli(*args, '--json'))['budget']
        self.assertEqual(budget['recommendation']['strategy'], 'round_robin')
        self.assertNotIn('--sample-from', budget['commands'][0])
        self.assertIn('median', budget['verify_command'])
        self.assertIn(str(sample), budget['verify_command'])

    def test_max_samples_generate_balanced_commands_and_replay_against_estimate(self):
        first = fixture(self.root / 'alt history', dict(core=9, astar=8), jobs=1, source=b'new')
        second = fixture(self.root / 'third', dict(core=3))
        args = ['--only', ONLY, '--max-count', '3', '--target-seconds', '18', '--output-root', self.root,
                '--balance-from', self.history, '--sample-from', 'alt history', second, '--statistic', 'max']
        result = json.loads(self.cli(*args, '--json'))
        budget = result['budget']
        times = dict(TIMES, core=9, astar=8)
        self.assertEqual(result['history']['seconds'], times)
        self.assertEqual(budget['recommendation'],
                         dict(count=2, strategy='balanced', peak_seconds=18, meets_target=True))
        for i, command in enumerate(budget['commands'], 1):
            self.assertIn(str(first.parent), command)
            self.assertIn(str(second), command)
            names = self.cli(*command[2:], '--list', script='check_all.py').splitlines()
            self.assertEqual(names, result['plans']['balanced']['shards'][i-1]['suites'])
            shard = dict(count=2, index=i, suites=list(times), seconds=times)
            measured = dict(times, core=10)
            fixture(self.root / f'part-{i}', {n: measured[n] for n in names}, shard=shard, jobs=1)
        verify = budget['verify_command'][2:-1]
        actual = json.loads(self.cli(*verify, '--json'))['actual']
        self.assertEqual(actual['measurements']['core'], dict(seconds=10, delta_seconds=1, notes=['inputs', 'jobs']))
        self.assertEqual(actual['peak_delta_seconds'], 1)
        verify[verify.index('max')] = 'median'
        self.assertIn('historical times', self.cli(*verify, code=2))

    def test_no_duplicate_weighting_or_invalid_samples(self):
        sample = fixture(self.root / 'sample', dict(core=3))
        copied = fixture(self.root / 'copy', dict(core=3, astar=7))
        args = [*self.args, '--sample-from']
        for paths in ([self.history.parent], [sample, sample.parent], [sample, copied]):
            self.assertIn('duplicate', self.cli(*args, *paths, code=2))
        outside = fixture(self.root / 'outside', dict(inventory=5))
        self.assertIn('any selected suite', self.cli(*args, outside, code=2))
        self.cli(*args, sample, '--refresh-from', copied, code=2)
        self.assertIn('requires --sample-from', self.cli(*self.args, '--statistic', 'max', code=2))
        self.assertIn('requires --balance-from', self.cli('--shard', '1/1', '--sample-from', sample,
                                                        '--list', script='check_all.py', code=2))
        raw = json.loads(sample.read_text())
        for patch, message in [({'status': 'failed'}, 'passing'), ({'complete': False}, 'completed'),
                               ({'results': [dict(raw['results'][0], seconds=0)]}, 'duration'),
                               ({'inputs': None}, 'stable inputs')]:
            sample.write_text(json.dumps(dict(raw, **patch)))
            self.assertIn(message, self.cli(*args, sample, code=2))
        sample.write_text(json.dumps(raw))
        (sample.parent / 'core.log').write_bytes(b'changed')
        self.assertIn('verified logs', self.cli(*args, sample, code=2))
        bad = fixture(self.root / 'bad', dict(core=5), log=b'missing')
        self.assertIn('missing counts', self.cli(*args, bad, code=2))

    def test_refuse_overlaps_mixed_sources_and_conflicting_shard_assignments(self):
        first = fixture(self.root / 'first', {'core': 1}, shard=dict(count=2, index=1, suites=['core', 'astar']))
        mixed = fixture(self.root / 'mixed', {'astar': 2}, source=b'other revision')
        other = fixture(self.root / 'other', {'traj': 3}, shard=dict(count=2, index=2, suites=['core', 'traj']))
        for path, expected in [(first, 'duplicate'), (mixed, 'stable inputs'), (other, 'disagree')]:
            message = self.cli(*self.args, '--refresh-from', first, '--refresh-from', path, code=2)
            self.assertIn(expected, message)
        outside = fixture(self.root / 'outside', {'inventory': 5})
        self.assertIn('any selected suite', self.cli(*self.args, '--refresh-from', outside, code=2))

    def test_no_invalid_refresh_can_fall_back_silently(self):
        fresh = fixture(self.root / 'fresh', {'core': 9})
        raw = json.loads(fresh.read_text())
        args = [*self.args, '--refresh-from', fresh]
        for update, message in [({'complete': False}, 'completed'), ({'jobs': False}, 'concurrency'),
                                ({'results': [dict(raw['results'][0], seconds=float('nan'))]}, 'duration'),
                                ({'results': [dict(raw['results'][0], status='failed', exit=1)]}, 'passing'),
                                ({'inputs': dict(raw['inputs'], final_sha256='1'*64)}, 'stable inputs')]:
            fresh.write_text(json.dumps(dict(raw, **update)))
            self.assertIn(message, self.cli(*args, code=2))
        no_counts = fixture(self.root / 'no-counts', {'core': 1}, log=b'incomplete')
        self.assertIn('missing counts', self.cli(*self.args, '--refresh-from', no_counts, code=2))
        fresh.write_text(json.dumps(raw))
        (fresh.parent / 'core.log').write_bytes(b'changed')
        self.assertIn('verified logs', self.cli(*args, code=2))
        output = self.root / 'never'
        runner = ['--only', ONLY, '--shard', '1/2', '--refresh-from', fresh, '--output', output]
        self.assertIn('requires --balance-from', self.cli(*runner, script='check_all.py', code=2))
        failed = self.cli(*runner, '--balance-from', self.history, script='check_all.py', code=2)
        self.assertIn('verified logs', failed)
        self.assertFalse(output.exists())
        (fresh.parent / 'core.log').write_bytes(TOTALS)
        (self.history.parent / 'core.log').unlink()
        self.assertIn('verified baseline', self.cli(*args, code=2))

    def test_invalid_selection_no_bad_or_overflowing_seconds_in_json(self):
        args = self.args
        for extra in (['--current'], ['--changed-since', 'HEAD'], ['--jobs', '0'], ['--count', '7']):
            self.cli(*args, *extra, code=2)
        for i, seconds in enumerate((0, True, float('inf'), float('nan'), None, sys.float_info.max)):
            bad = fixture(self.root / f'bad{i}', dict.fromkeys(TIMES, seconds))
            self.cli(*args[:-1], bad, '--json', code=2)
        missing = fixture(self.root / 'missing', {'core': 5})
        self.assertIn('each selected suite', self.cli(*args[:-1], missing, code=2))

    def holdout(self, sample, *reports, code=0):
        return self.cli('--balance-from', self.history, '--sample-from', sample, '--holdout',
                        *reports, script='check_holdout.py', code=code)

    def test_holdout_compares_original_groups_without_rebalancing(self):
        first, second = self.parts(source=b'independent')
        sample = fixture(self.root / 'extra', dict(core=17, embedding=9, motion_lab=6), jobs=1,
                         log=TOTALS.replace(b'passed=3', b'passed=4'))
        result = json.loads(self.holdout(sample, second, first, '--json'))
        self.assertEqual(result['strategy'], 'balanced')
        self.assertEqual(result['history']['samples']['multiple'], 3)
        self.assertEqual(result['jobs'], 2)
        replay = result['replay']
        self.assertEqual(replay['peak_seconds'], 23)
        self.assertEqual(replay['measurements']['core']['notes'], ['counts', 'inputs', 'jobs'])
        self.assertEqual(replay['measurements']['traj']['notes'], ['inputs'])
        # These alternate weights would move suites. All predictions still
        # use the archived group order and overlap two jobs per shard.
        for key, times in [('baseline', [7, 7]), ('median', [8, 11]), ('max', [9, 17])]:
            estimate = result['estimates'][key]
            self.assertEqual(estimate['matches_assignment'], key == 'baseline')
            self.assertEqual([s['estimated_seconds'] for s in estimate['shards']], times)
            self.assertEqual([s['suites'] for s in estimate['shards']],
                             [s['suites'] for s in replay['shards']])
            self.assertEqual(estimate['peak_delta_seconds'], 23-max(times))
            self.assertAlmostEqual(estimate['peak_delta_percent'], (23-max(times))*100/23)
            self.assertEqual(estimate['shards'][0]['largest_underestimate'], 'motion_lab')
        high = result['estimates']['max']
        self.assertEqual(high['shard_mae_seconds'], 12)
        self.assertEqual(high['largest_shard'], 1)
        self.assertEqual(high['largest_suite'], 'core')
        self.assertEqual(high['suites']['core'], dict(shard=2, estimated_seconds=17, delta_seconds=-16))
        self.assertIn('motion_lab +14.00s', self.holdout(sample, first, second))
        self.assertIn('stable inputs', self.holdout(sample, first, second, '--current', code=2))

    def test_holdout_round_robin_overestimate_and_single_sample_fallback(self):
        parts = self.parts(False, source=b'independent')
        sample = fixture(self.root / 'extra', dict(core=49))
        result = json.loads(self.holdout(sample, *parts, '--json'))
        self.assertEqual(result['strategy'], 'round_robin')
        high = result['estimates']['max']
        self.assertIsNone(high['matches_assignment'])
        self.assertIsNone(high['shards'][0]['largest_underestimate'])
        self.assertEqual(high['peak_delta_seconds'], -26)
        self.assertLess(high['peak_delta_percent'], 0)
        self.assertEqual(high['suites']['astar']['estimated_seconds'], TIMES['astar'])

    def test_holdout_rejects_even_one_shared_observation_in_another_report(self):
        parts = self.parts(source=b'independent')
        copy = fixture(self.root / 'copy', dict(motion_lab=20), source=b'independent')
        self.assertIn('motion_lab already used', self.holdout(copy, *parts, code=2))
        self.assertIn('already used', self.holdout(parts[0], *parts, code=2))
        # The baseline must cover every suite even when one passed shard is available.
        self.history = copy
        extra = fixture(self.root / 'other', dict(core=10))
        self.assertIn('cover each', self.holdout(extra, *parts, code=2))

    def test_holdout_requires_independent_baseline_and_valid_measured_shards(self):
        first, second = self.parts()
        sample = fixture(self.root / 'extra', dict(core=9))
        self.assertIn('already used', self.holdout(sample, first, second, code=2))
        for subset in ([first], [first, first], [first, second, self.history]):
            self.assertIn('one report per shard', self.holdout(sample, *subset, code=2))
        raw = json.loads(first.read_text())
        for change, expected in [({'complete': False}, 'completed'), ({'status': 'failed'}, 'passing'),
                                 ({'jobs': 1}, 'same concurrency'), ({'inputs': None}, 'stable inputs')]:
            first.write_text(json.dumps(dict(raw, **change)))
            self.assertIn(expected, self.holdout(sample, first, second, code=2))
        first.write_text(json.dumps(raw))
        (second.parent / 'core.log').write_bytes(b'tampered')
        self.assertIn('verified logs', self.holdout(sample, first, second, code=2))


if __name__ == '__main__':
    unittest.main()
