"""Exercise the offline input and archived-log checks without invoking Julia."""

import contextlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('offline_evidence', SCRIPTS / 'check_all.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
JULIA = 'JULIAFUN_TEST_TOTALS passed=9 failed=0 errors=0 broken=0\n'
PYTHON = 'Ran 2 tests in 0.1s\n\nOK\n'


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name).resolve()
        self.checkout = self.root / 'first'
        scripts = self.checkout / 'scripts'
        scripts.mkdir(parents=True)
        for name in ('check_all.py', 'check_report.py'):
            shutil.copy(SCRIPTS / name, scripts / name)
        self.source = self.checkout / 'model.jl'
        self.source.write_text('x = 1\n')
        self.lock = self.checkout / 'Manifest-v1.12.toml'
        self.lock.write_text('julia_version = "1.12.6"\n')
        self.number = 0

    def run_fixtures(self, names=('core', 'inventory'), jobs=1, change=False):
        self.number += 1
        out = self.root / f'run{self.number}'
        rows = []
        for name in names:
            sample = PYTHON if name in runner._PYTHON_SUITES else JULIA
            program = 'print(' + repr(sample) + ')'
            if change and name == 'core':
                program += '; from pathlib import Path; Path("model.jl").write_text("x = 2")'
            rows.append((name, [sys.executable, '-c', program]))
        with patch.object(runner, 'ROOT', self.checkout), contextlib.redirect_stdout(io.StringIO()):
            code = runner.run_matrix(rows, out, dict(os.environ), 10, full_run=False, jobs=jobs)
        self.assertEqual(code, 0)
        return out

    def read(self, *args, code=0, checkout=None):
        script = (checkout or self.checkout) / 'scripts' / 'check_report.py'
        result = subprocess.run([sys.executable, str(script), '--json', *args],
                                cwd=self.root, text=True, capture_output=True)
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        return json.loads(result.stdout)

    def test_serial_parallel_and_relocated_reports(self):
        serial = self.run_fixtures(('core',))
        parallel = self.run_fixtures(('runner', 'inventory'), jobs=2)
        archive = self.root / 'copied'
        parallel.rename(archive)
        moved = self.root / 'second'
        shutil.copytree(self.checkout, moved)
        (moved / 'model.jl').touch()
        (moved / '.upgrade_loop').mkdir()
        (moved / '.upgrade_loop' / 'summary.py').write_text('changed')
        report = self.read('--current', serial, archive, checkout=moved)
        self.assertEqual(report['test_counts']['passed'], 11)
        self.assertTrue(report['verification']['verified'])
        self.assertFalse(report['full_run'])
        self.assertEqual(report['verification']['logs']['verified'], ['core', 'runner', 'inventory'])
        first, second = report['verification']['sources']
        self.assertEqual(first['sha256'], second['sha256'])
        self.assertEqual(len(first['sha256']), 64)
        self.assertEqual(self.read('--verify', archive)['verification']['inputs'], 'matched')

    def test_replaced_and_missing_logs_do_not_contribute(self):
        out = self.run_fixtures()
        (out / 'core.log').write_text(JULIA.replace('passed=9', 'passed=900'))
        (out / 'inventory.log').unlink()
        report = self.read(out, code=1)
        self.assertEqual(report['verification']['logs'], {'changed': ['core'], 'missing': ['inventory']})
        self.assertEqual(report['test_counts']['passed'], 0)
        self.assertEqual(report['test_counts']['unavailable'], ['core'])
        fresh = self.run_fixtures(('core',))
        self.assertEqual(self.read(out, fresh, code=1)['test_counts']['passed'], 9)
        inventory = self.run_fixtures(('inventory',))
        self.assertTrue(self.read('--verify', out, fresh, inventory)['verification']['verified'])

    def test_old_reports_are_readable_but_unverified(self):
        out = self.run_fixtures()
        summary = out / 'summary.json'
        raw = json.loads(summary.read_text())
        raw.pop('inputs')
        for row in raw['results']:
            row.pop('log_sha256')
        summary.write_text(json.dumps(raw))
        self.assertEqual(self.read(out)['test_counts']['passed'], 9)
        self.assertEqual(self.read(out, '--verify', code=1)['verification']['inputs'], 'unrecorded')
        self.assertFalse(self.read(out, '--current', code=1)['verification']['verified'])

    def test_manifest_and_code_changes_are_distinct_from_log_integrity(self):
        old = self.run_fixtures(('core',))
        self.lock.write_text('julia_version = "1.12.7"\n')
        new = self.run_fixtures(('runner',))
        self.assertTrue(self.read(old, '--verify')['verification']['verified'])
        check = self.read(old, '--current', code=1)['verification']
        self.assertEqual(check['inputs'], 'different')
        self.assertEqual(check['sources'][0]['different_files'], [self.lock.name])
        self.assertEqual(self.read(old, new)['verification']['inputs'], 'mixed')
        self.assertFalse(self.read('--verify', old, new, code=1)['verification']['verified'])
        latest = self.run_fixtures(('core',))
        merged = self.read('--current', old, new, latest)
        self.assertEqual([r['source'] for r in merged['verification']['sources']], [2, 3])
        self.source.unlink()
        (self.checkout / 'replacement.py').write_text('x = 1')
        check = self.read(latest, '--current', code=1)['verification']
        self.assertEqual(check['sources'][0]['different_files'], ['model.jl', 'replacement.py'])

    def test_drift_while_running_survives_relocation(self):
        for jobs in (1, 2):
            self.source.write_text('x = 1')
            run = self.run_fixtures(jobs=jobs, change=True)
            report = self.read(run, '--verify', code=1)
            self.assertEqual(report['verification']['inputs'], 'changed')
            self.assertEqual(report['verification']['sources'][0]['changed_during_run'], ['model.jl'])
            self.assertTrue(report['complete'])
            self.assertEqual(report['status'], 'passed')

    def test_malformed_checksum_or_metadata(self):
        out = self.run_fixtures()
        summary = out / 'summary.json'
        saved = summary.read_text()
        for bad in ('files', 'changed', 'log'):
            raw = json.loads(saved)
            if bad == 'files':
                raw['inputs']['files']['model.jl'] = 'f' * 64
            elif bad == 'changed':
                raw['inputs']['changed'] = [42]
            else:
                raw['results'][0]['log_sha256'] = ''
            summary.write_text(json.dumps(raw))
            check = self.read(out, code=1)
            self.assertFalse(check['verification']['verified'])
            if bad == 'log':
                self.assertEqual(check['test_counts']['passed'], 0)
            else:
                self.assertEqual(check['verification']['inputs'], 'invalid')

    def test_later_suite_cannot_replace_completed_log(self):
        out = self.root / 'race'
        modified = JULIA.replace('passed=9', 'passed=100')
        mutation = f'from pathlib import Path;Path({str(out/"core.log")!r}).write_text({modified!r})'
        rows = [('core', [sys.executable, '-c', f'print({JULIA!r})']),
                ('inventory', [sys.executable, '-c', mutation])]
        with patch.object(runner, 'ROOT', self.checkout), contextlib.redirect_stdout(io.StringIO()):
            code = runner.run_matrix(rows, out, dict(os.environ), 10, full_run=False)
        saved = json.loads((out / 'summary.json').read_text())
        self.assertEqual(code, 1)
        self.assertEqual(saved['results'][0]['status'], 'log_error')
        self.assertEqual(saved['test_counts']['passed'], 0)
        self.assertEqual(self.read(out, code=1)['verification']['logs']['changed'], ['core'])

    def test_input_read_failure_does_not_block_other_diagnostics(self):
        with patch.object(runner, 'source_snapshot', return_value={
                'profile': runner.INPUT_PROFILE, 'error': 'PermissionError'}):
            out = self.run_fixtures()
        ordinary = self.read(out)
        self.assertEqual(ordinary['test_counts']['passed'], 9)
        self.assertEqual(ordinary['verification']['inputs'], 'unavailable')
        self.assertFalse(self.read(out, '--verify', code=1)['verification']['verified'])

    def test_identical_manifest_fallback_is_portable(self):
        baseline = runner.source_snapshot(self.checkout)
        fallback = self.checkout / 'Manifest.toml'
        shutil.copyfile(self.lock, fallback)
        same = runner.source_snapshot(self.checkout)
        self.assertEqual(same['duplicate_manifests'], ['Manifest.toml'])
        self.assertEqual(same['files'], baseline['files'])
        self.assertEqual(same['sha256'], baseline['sha256'])
        fallback.write_text('julia_version = "1.12.7"')
        changed = runner.source_snapshot(self.checkout)
        self.assertNotEqual(changed['sha256'], baseline['sha256'])
        self.assertIn('Manifest.toml', changed['files'])
        fallback.unlink()
        subdir = self.checkout / 'another'
        subdir.mkdir()
        shutil.copyfile(self.lock, subdir / 'Manifest.toml')
        elsewhere = runner.source_snapshot(self.checkout)
        self.assertNotEqual(elsewhere['sha256'], baseline['sha256'])
        self.assertIn('another/Manifest.toml', elsewhere['files'])

    def test_html_template_is_an_input_but_exports_are_not(self):
        examples = self.checkout / 'examples'
        examples.mkdir()
        template = examples / 'motion_lab.html'
        template.write_text('<div>template</div>')
        before = runner.source_snapshot(self.checkout)
        (examples / 'output.html').write_text('<div>report</div>')
        self.assertEqual(before, runner.source_snapshot(self.checkout))
        template.write_text('<div>updated template</div>')
        after = runner.source_snapshot(self.checkout)
        self.assertEqual(runner.changed_files(before['files'], after['files']), ['examples/motion_lab.html'])

    def test_require_all_uses_the_current_suite_list(self):
        names = [name for name, _ in runner.commands('julia')]
        first, second = self.run_fixtures(names[::2], jobs=4), self.run_fixtures(names[1::2], jobs=4)
        partial = self.read('--require-all', first, code=1)
        self.assertEqual(partial['coverage']['missing'], sorted(names[1::2]))
        full = self.read(first, second, '--require-all', '--current')
        self.assertTrue(full['coverage']['complete'])
        self.assertTrue(full['merged'])
        self.assertFalse(full['full_run'])
        extra = self.run_fixtures(('obsolete',))
        expanded = self.read(first, second, extra, '--require-all', code=1)
        self.assertEqual(expanded['coverage']['unexpected'], ['obsolete'])


if __name__ == '__main__':
    unittest.main()
