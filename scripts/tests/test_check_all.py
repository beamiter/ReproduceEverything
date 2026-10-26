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


class RunnerTests(unittest.TestCase):
    def test_list_is_read_only_and_needs_no_julia(self):
        result = subprocess.run([sys.executable, str(SCRIPT), '--list',
                                 '--julia', '/missing/julia'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('full_e2e', result.stdout.splitlines())
        self.assertIn('runner', result.stdout.splitlines())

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
                'import check_all as r; '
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
            worker = ('import pathlib,time; time.sleep(1.5); '
                      f'pathlib.Path({str(marker)!r}).write_text("escaped")')
            parent = ("import pathlib,signal,subprocess,sys,time; "
                      "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                      f"p=subprocess.Popen([sys.executable,'-c',{worker!r}]); "
                      f"pathlib.Path({str(pidfile)!r}).write_text(str(p.pid)); "
                      "time.sleep(60)")
            unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                                         start_new_session=True)
            try:
                # Shorten only the TERM grace period; the timeout path is real.
                stop = runner.stop_process
                with patch.object(runner, 'stop_process',
                                  side_effect=lambda child: stop(child, grace_seconds=0.1)):
                    result = runner.run_suite('timeout', [sys.executable, '-c', parent],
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


if __name__ == '__main__':
    unittest.main()
