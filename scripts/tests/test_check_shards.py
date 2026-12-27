"""Exercise the planner as a standalone CLI, using raw runner artifacts."""

import hashlib
import json
import pathlib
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

    def test_invalid_selection_no_bad_or_overflowing_seconds_in_json(self):
        args = self.args
        for extra in (['--current'], ['--changed-since', 'HEAD'], ['--jobs', '0'], ['--count', '7']):
            self.cli(*args, *extra, code=2)
        for i, seconds in enumerate((0, True, float('inf'), float('nan'), None, sys.float_info.max)):
            bad = fixture(self.root / f'bad{i}', dict.fromkeys(TIMES, seconds))
            self.cli(*args[:-1], bad, '--json', code=2)
        missing = fixture(self.root / 'missing', {'core': 5})
        self.assertIn('each selected suite', self.cli(*args[:-1], missing, code=2))


if __name__ == '__main__':
    unittest.main()
