"""Count only successful Julia assertions and Python test cases, once per suite."""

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
