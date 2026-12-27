"""Count only successful Julia assertions and Python test cases, once per suite."""

import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1]
REPORT = SCRIPTS / 'check_report.py'
JULIA = 'JULIAFUN_TEST_TOTALS passed=47 failed=0 errors=0 broken=2\n'
TABLE = 'Test Summary:    | Pass  Total  Time\nAn example set   |    3      3  1.0s\n'
PYTHON = 'Ran 13 tests in 1.091s\n\nOK (skipped=3, expected failures=1)\n'


def save_fixture(root, cases, complete=True, selected=None):
    root.mkdir()
    rows = []
    for name, status, text in cases:
        if text is not None:
            (root / (name + '.log')).write_text(text)
        rows.append(dict(suite=name, status=status, exit=0 if status == 'passed' else 1,
                         log='/original/old/' + name + '.log'))
    report = dict(schema=1, full_run=False, complete=complete, results=rows,
                  selected=selected or [row['suite'] for row in rows])
    (root / 'summary.json').write_text(json.dumps(report))


class ReportTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = pathlib.Path(work.name)

    def read(self, *paths, code=0):
        result = subprocess.run([sys.executable, str(REPORT), '--json', *paths],
                                cwd=self.root, text=True, capture_output=True)
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        return json.loads(result.stdout) if code != 2 else result.stderr

    def test_archived_logs_and_examples(self):
        directory = self.root / 'copied'
        save_fixture(directory, [('ankle', 'passed', TABLE + JULIA),
                                 ('desktop_visual', 'passed', TABLE * 2),
                                 ('waterlily', 'passed', 'Testing\n' + TABLE * 3),
                                 ('python', 'passed', 'expected CLI diagnostic\n' + PYTHON),
                                 ('waterlily_lifecycle', 'passed', 'Ran 1 test in 3.01s\n\nOK\n'),
                                 ('core_example', 'passed', JULIA)])
        original = (directory / 'summary.json').read_bytes()
        report = self.read(directory / 'summary.json')
        self.assertEqual(report['test_counts']['passed'], 47 + 6 + 9 + 9 + 1)
        self.assertEqual(report['test_counts']['skipped'], 3)
        self.assertEqual(report['test_counts']['expected_failures'], 1)
        self.assertEqual(report['test_counts']['broken'], 2)
        self.assertEqual(report['test_counts']['other'], ['core_example'])
        self.assertEqual((directory / 'summary.json').read_bytes(), original)

    def test_latest_selection_replaces_an_older_success(self):
        old, new = self.root / 'old', self.root / 'new'
        save_fixture(old, [('core', 'passed', JULIA), ('runner', 'passed', PYTHON)])
        save_fixture(new, [('core', 'failed', JULIA)])
        failed = self.read(old, new, code=1)
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual(failed['test_counts']['passed'], 9)
        self.assertEqual(failed['test_counts']['unavailable'], ['core'])
        self.assertEqual([row['source'] for row in failed['results']], [2, 1])
        self.assertNotIn('test_counts', failed['results'][0])
        replaced = self.read(new, old, old)
        self.assertTrue(replaced['merged'])
        self.assertFalse(replaced['full_run'])
        self.assertEqual(replaced['test_counts']['passed'], 56)

    def test_interruption_cannot_reuse_a_selected_but_unstarted_result(self):
        old, new = self.root / 'old', self.root / 'new'
        save_fixture(old, [('core', 'passed', JULIA)])
        save_fixture(new, [('runner', 'passed', PYTHON)], False, ['runner', 'core'])
        combined = self.read(old, new, code=1)
        self.assertFalse(combined['complete'])
        self.assertEqual(combined['results'][0]['status'], 'not_run')
        self.assertEqual(combined['test_counts']['unavailable'], ['core'])
        self.assertEqual(combined['test_counts']['passed'], 9)

    def test_unknown_or_partial_counts_are_explicit(self):
        bad = self.root / 'bad'
        save_fixture(bad, [('waterlily', 'passed', TABLE + 'Test Summary: | Pass Total Time\n'),
                           ('core', 'passed', JULIA * 2),
                           ('ankle', 'passed', TABLE + JULIA.replace('failed=0', 'failed=1')),
                           ('python', 'passed', PYTHON.replace('OK', 'FAILED')),
                           ('runner', 'passed', PYTHON.replace('13 tests', '1 test')),
                           ('planned_ankle', 'passed', None)])
        combined = self.read(bad, code=1)
        self.assertEqual(combined['status'], 'passed')
        self.assertEqual(combined['test_counts']['passed'], 0)
        self.assertEqual(combined['test_counts']['unavailable'], combined['selected'])

    def test_duplicate_or_inconsistent_suite_records_are_rejected(self):
        for index, selected in enumerate((['core', 'core'], ['core', 'runner'], ['../other'], ['dl'])):
            directory = self.root / str(index)
            save_fixture(directory, [('core', 'passed', JULIA)], selected=selected)
            self.assertIn('error:', self.read(directory, code=2))

    def test_e2e_settings_follow_the_retained_result(self):
        first, second = self.root / 'normal', self.root / 'fast'
        for path, optimization, isolated in ((first, 'default', True), (second, '-O0', False)):
            save_fixture(path, [('full_e2e', 'passed', JULIA)])
            file = path / 'summary.json'
            value = json.loads(file.read_text())
            value['e2e_settings'] = dict(optimization=optimization, isolated=isolated)
            file.write_text(json.dumps(value))
        for paths, level in (((first, second), '-O0'), ((second, first), 'default')):
            kept = self.read(*paths)['results'][0]
            self.assertEqual(kept['e2e_settings']['optimization'], level)
            self.assertEqual(kept['e2e_settings']['isolated'], level == 'default')

    def test_serial_and_parallel_summaries_include_the_same_counts(self):
        # Exercise the real launchers using fast fixture commands.
        program = (
            f'import sys,os,pathlib; sys.path.insert(0,{str(SCRIPTS)!r}); import check_all as r; '
            f'rows=[(n,[sys.executable,"-c","print("+repr(t)+")"]) for n,t in '
            f'[("core",{JULIA!r}),("python",{PYTHON!r}),("inventory","ok")]]; '
            'raise SystemExit(r.run_matrix(rows,pathlib.Path(sys.argv[1]),dict(os.environ),'
            '10,full_run=False,jobs=int(sys.argv[2])))')
        counts = []
        for jobs in (1, 2):
            directory = self.root / str(jobs)
            subprocess.run([sys.executable, '-c', program, str(directory), str(jobs)],
                           check=True, stdout=subprocess.DEVNULL)
            data = json.loads((directory / 'summary.json').read_text())
            self.assertEqual(data['test_counts'], self.read(directory)['test_counts'])
            self.assertEqual(data['results'][0]['test_counts']['passed'], 47)
            self.assertEqual(data['test_counts']['passed'], 56)
            counts.append(data['test_counts'])
        self.assertEqual(counts[0], counts[1])

    def timed(self, name, measurements, *, jobs=1, version='3.12.1', revision='one'):
        """Build ordinary completed reports with individually checkable logs."""
        root = self.root / name
        save_fixture(root, [(suite, 'passed', JULIA) for suite in measurements])
        path = root / 'summary.json'
        report = json.loads(path.read_text())
        files = {'example.jl': hashlib.sha256(revision.encode()).hexdigest()}
        profile = 'juliafun-offline-v1'
        digest = hashlib.sha256(json.dumps([profile, files], sort_keys=True,
                                           separators=(',', ':')).encode()).hexdigest()
        report.update(python_version=version,
                      inputs=dict(profile=profile, files=files, sha256=digest, final_sha256=digest))
        if jobs != 1:
            report['jobs'] = jobs
        for row in report['results']:
            suite = row['suite']
            row.update(seconds=measurements[suite],
                       log_sha256=hashlib.sha256((root / (suite + '.log')).read_bytes()).hexdigest())
        path.write_text(json.dumps(report))
        return root

    def test_optional_times_invalid_values_and_legacy_reports(self):
        bad = [False, True, None, '5', [], {}, -1, 0, float('inf'), float('nan'), 10**400]
        suites = {f'suite{i}': value for i, value in enumerate(bad)}
        current = self.timed('current', dict(suites, one=3, two=3, three=7))
        result = self.read('--verify', current)
        self.assertTrue(result['verification']['verified'])
        self.assertEqual(result['timing']['slowest'], ['three', 'one', 'two'])
        self.assertEqual(result['timing']['unavailable'], list(suites))
        self.assertTrue(all('seconds' not in r for r in result['results'] if r['suite'] in suites))
        legacy = self.root / 'legacy'
        save_fixture(legacy, [('three', 'passed', JULIA)])
        merged = self.read(current, legacy)
        self.assertEqual(merged['timing']['slowest'], ['one', 'two'])
        self.assertNotIn('seconds', merged['results'][-1])

    def test_attempts_audit_recovery_without_altering_verification_or_baseline(self):
        first = self.timed('first', {'core': 13, 'inventory': 3, 'drive_lab': 8}, jobs=2)
        second = self.timed('second', {'core': 9, 'inventory': 6})
        third = self.timed('third', {'core': 10})
        path = first / 'summary.json'
        raw = json.loads(path.read_text())
        raw['results'][0].update(status='failed', exit=1)
        path.write_text(json.dumps(raw))
        args = ('--verify', '--baseline', first, first, second, third)
        merged = self.read('--attempts', *args)
        audit = merged.pop('attempts')
        self.assertEqual(merged, self.read(*args))
        self.assertEqual(merged['test_counts']['passed'], 94)
        self.assertEqual((audit['repeat_count'], audit['repeat_seconds']), (3, 25))
        self.assertEqual((audit['after_pass_count'], audit['after_pass_seconds']), (2, 16))
        self.assertEqual(set(audit['suites']), {'core', 'inventory'})
        core = audit['suites']['core']
        self.assertEqual(core['outcome'], 'recovered')
        self.assertEqual([e['jobs'] for e in core['events']], [2, 1, 1])
        self.assertEqual([e['kind'] for e in core['events']], ['first', 'repeat', 'repeat'])
        self.assertEqual(audit['suites']['inventory']['outcome'], 'passed_again')
        text = subprocess.check_output([sys.executable, str(REPORT), '--attempts', *args], text=True)
        self.assertIn('core: recovered', text)
        self.assertIn('2 repeats, 16.00s', text)

    def test_attempts_distinguish_changed_inputs_and_new_failure(self):
        first = self.timed('first', {'core': 3})
        failed = self.timed('timeout', {'core': 15})
        revised = self.timed('revised', {'core': 4}, revision='two')
        path = failed / 'summary.json'
        raw = json.loads(path.read_text())
        raw['results'][0].update(status='timeout', exit=None)
        path.write_text(json.dumps(raw))
        result = self.read('--attempts', '--verify', first, failed, code=1)
        self.assertEqual(result['attempts']['suites']['core']['outcome'], 'new_failure')
        self.assertEqual(result['attempts']['after_pass_seconds'], 15)
        changed = self.read('--attempts', '--verify', failed, revised)
        self.assertEqual(changed['attempts']['suites']['core']['outcome'], 'passed_after_change')
        self.assertEqual(changed['attempts']['after_pass_count'], 0)
        self.assertEqual(changed['verification']['inputs'], 'matched')
        self.assertEqual(self.read('--attempts', failed, first)['attempts']['suites']['core']['outcome'],
                         'recovered')

    def test_attempts_exclude_copies_unverified_timing_and_not_run(self):
        first = self.timed('first', {'core': 3, 'inventory': 1})
        copied = self.timed('copy', {'core': 3, 'inventory': 1})
        untimed = self.timed('untimed', {'core': None})
        altered = self.timed('altered', {'core': 40})
        (altered / 'core.log').write_text('modified')
        last = self.timed('last', {'core': 2})
        result = self.read('--attempts', '--verify', first, copied, untimed, altered, last)
        audit = result['attempts']
        events = audit['suites']['core']['events']
        self.assertEqual([e['kind'] for e in events],
                         ['first', 'duplicate', 'untimed', 'unverified', 'repeat'])
        self.assertEqual(events[1]['duplicate_of'], 1)
        self.assertEqual(events[3]['log_status'], 'changed')
        self.assertEqual((audit['repeat_count'], audit['repeat_seconds']), (1, 2))
        self.assertEqual(audit['suites']['inventory']['outcome'], 'insufficient')
        pending = self.root / 'pending'
        save_fixture(pending, [], complete=False, selected=['core'])
        result = self.read('--attempts', first, pending, code=1)
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['attempts']['suites']['core']['events'][-1]['kind'], 'pending')
        self.assertEqual(result['attempts']['repeat_count'], 0)

    def test_attempts_exclude_unstable_inputs_and_handle_overflow(self):
        changed = self.timed('changed', {'core': 25})
        path = changed / 'summary.json'
        raw = json.loads(path.read_text())
        raw['inputs']['final_sha256'] = 'f'*64
        path.write_text(json.dumps(raw))
        reports = [self.timed(f'r{i}', {'core': t}) for i,t in enumerate((3, 1e308, 1.1e308))]
        audit = self.read('--attempts', '--verify', changed, *reports)['attempts']
        self.assertEqual(audit['suites']['core']['events'][0]['input_status'], 'changed')
        self.assertEqual(audit['repeat_count'], 2)
        self.assertIsNone(audit['repeat_seconds'])
        self.assertIsNone(audit['after_pass_seconds'])

    def test_replacement_timeouts_and_incomplete_measurements(self):
        previous = self.timed('old', {'first': 2, 'second': 4, 'third': 5})
        recent = self.timed('new', {'first': 9, 'second': 1})
        path = recent / 'summary.json'
        report = json.loads(path.read_text())
        report.update(complete=False, selected=['first', 'second', 'third'])
        report['results'][0].update(status='timeout', exit=-15)
        report['results'][1].update(status='running', exit=None)
        path.write_text(json.dumps(report))
        combined = self.read('--baseline', previous, previous, recent, code=1)
        self.assertEqual(combined['timing']['slowest'], ['first'])
        self.assertEqual(combined['timing']['unavailable'], ['second', 'third'])
        self.assertEqual(combined['results'][0]['seconds'], 9)
        self.assertTrue(all('reason' in pair for pair in combined['timing']['comparison']['suites'].values()))

    def test_timing_deltas_follow_each_verified_source_and_do_not_change_status(self):
        old = self.timed('old', {'inventory': 10, 'core': 12, 'drive_lab': 4}, jobs=2)
        retry = self.timed('retry', {'inventory': 5})
        recent = self.timed('new', {'inventory': 6, 'core': 1, 'drive_lab': 2, 'core_example': 2})
        (old / 'drive_lab.log').write_text('modified')
        current = self.read('--verify', '--baseline', old, '--baseline', retry, recent)
        self.assertEqual(current['sources'], [str(recent / 'summary.json')])
        self.assertTrue(current['verification']['verified'])
        pairs = current['timing']['comparison']['suites']
        self.assertEqual(pairs['core'], {'delta_seconds': -11, 'notes': ['jobs']})
        self.assertEqual(pairs['inventory'], {'delta_seconds': 1, 'notes': []})
        self.assertEqual(pairs['drive_lab'], {'reason': 'unverified evidence'})
        self.assertEqual(pairs['core_example'], {'reason': 'no baseline'})
        (recent / 'core.log').unlink()
        damaged = self.read('--baseline', old, recent, code=1)
        self.assertEqual(damaged['timing']['comparison']['suites']['core']['reason'], 'unverified evidence')

    def test_diagnose_mismatched_inputs_counts_and_runtime_settings(self):
        old = self.timed('old', {'full_e2e': 4}, version='3.10.0')
        new = self.timed('new', {'full_e2e': 9}, revision='two')
        for root in (old, new):
            path = root / 'summary.json'
            raw = json.loads(path.read_text())
            raw['e2e_settings'] = dict(optimization='default', isolated=root == old)
            if root == old:
                log = root / 'full_e2e.log'
                log.write_text(JULIA.replace('47', '40'))
                raw['results'][0]['log_sha256'] = hashlib.sha256(log.read_bytes()).hexdigest()
            path.write_text(json.dumps(raw))
        compared = self.read('--verify', '--baseline', old, new)
        pair = compared['timing']['comparison']['suites']['full_e2e']
        self.assertEqual(pair['delta_seconds'], 5)
        self.assertEqual(set(pair['notes']), {'inputs', 'python_version', 'counts', 'e2e_settings'})

    def test_slowest_and_delta_order_keep_missing_pairs_last(self):
        old = self.timed('old', {'inventory': 5, 'core': 15})
        new = self.timed('new', {'core': 9, 'inventory': 6, 'drive_lab': 20})
        def names(*args):
            text = subprocess.check_output([sys.executable, str(REPORT), *args, new], text=True)
            return [line.split()[0] for line in text.splitlines() if line.split()[1:2] == ['passed']]
        self.assertEqual(names('--sort', 'slowest'), ['drive_lab', 'core', 'inventory'])
        self.assertEqual(names('--sort', 'delta', '--baseline', old), ['inventory', 'core', 'drive_lab'])
        bad = subprocess.run([sys.executable, str(REPORT), '--sort', 'delta', new],
                             capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)
        self.assertIn('requires --baseline', bad.stderr)
