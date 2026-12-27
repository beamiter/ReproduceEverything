"""Exercise Ape-X process recovery without launching Julia or installing Flux."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
SUPERVISOR = ROOT / 'scripts/apex_supervisor.py'
LEARNER = r"""#!/usr/bin/env python3
import os
from pathlib import Path
import signal
import sys

directory = Path(sys.argv[-4])
interval, start, crash = map(int, sys.argv[-3:])
mode = os.environ['APEX_FIXTURE']
with (directory / 'calls').open('a') as calls:
    print(start, crash, file=calls)
if mode == 'error':
    sys.exit('learner failed')
if mode == 'unexpected_exit':
    sys.exit(86)
if mode == 'cancel':
    (directory / 'ready').touch()
    signal.pause()
attempt = len((directory / 'calls').read_text().splitlines())
if start:
    assert (directory / f'checkpoint-{start}.jls').read_text() == str(start)
    if mode == 'lost_after_resume':
        (directory / f'checkpoint-{start}.jls').unlink()
        os.kill(os.getpid(), signal.SIGKILL)

rows = Path(__file__).with_name('reference').read_text().splitlines()
for update in range(16 * start + 1, 257):
    row = rows[update - 1]
    if mode == 'short_retry' and attempt == 2 and update == 133:
        os.kill(os.getpid(), signal.SIGKILL)
    if update == 141 and ((mode == 'diverge' and start) or (mode == 'short_retry' and attempt == 3)):
        row = f'update={update} sha256=' + 'a' * 64
    if mode == 'skip' and update == 201:
        continue
    if mode == 'truncated' and update == 128:
        row = row[:-1]
    if mode == 'supervisor_kill' and attempt == 1 and update == 150:
        print(row[:24], end='', flush=True)
        (directory / 'ready').touch()
        signal.pause()
    if mode == 'kill' and start == 4 and update == 150:
        print(row[:24], end='', flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
    print(row, flush=True)
    if mode == 'repeat':
        os.kill(os.getpid(), signal.SIGKILL)
    if update == crash:
        if mode == 'missing_earlier':
            (directory / 'checkpoint-4.jls').unlink()
        if mode == 'empty':
            (directory / 'checkpoint-8.jls').write_bytes(b'')
        if mode == 'ahead':
            (directory / 'checkpoint-12.jls').write_text('12')
        if mode == 'early_publication':
            (directory / 'checkpoint-8.jls').write_text('8')
        if mode == 'missing_latest':
            (directory / 'checkpoint-8.jls').unlink()
        sys.exit(86)
    if update % (16 * interval) == 0 and update < 256:
        batch = update // 16
        if mode == 'missing_file' and batch == 12:
            continue
        with (directory / f'checkpoint-{batch}.jls').open('x') as checkpoint:
            checkpoint.write(str(batch))
if mode == 'wrong_totals':
    rows[-1] = rows[-1].replace('updated=8192', 'updated=8191')
if mode == 'wrong_value':
    rows[-2] = rows[-2].replace('Q_later=0.8', 'Q_later=0.7')
print(rows[-2])
if mode != 'incomplete':
    if mode == 'report_mismatch' and attempt == 2:
        rows[-1] = rows[-1][:-1] + 'a'
    print(rows[-1], flush=True)
    if mode == 'report_mismatch' and attempt == 1:
        os.kill(os.getpid(), signal.SIGKILL)
"""


@unittest.skipUnless(os.name == 'posix', 'uses a POSIX executable and signals')
class ApexSupervisorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.julia = self.root / 'fake julia'
        self.julia.write_text(LEARNER)
        self.julia.chmod(0o700)
        summary = next(line for line in (ROOT / 'evidence/rl-apex/training.txt').read_text().splitlines()
                       if line.startswith('seed=941 '))
        self.rows = [f'update={i} sha256={i:064x}\n' for i in range(1, 257)]
        self.rows += [summary + '\n', 'complete updates=256 inserted=768 sampled=8192 '
                      'updated=8192 stale=0 sha256=' + 'f' * 64 + '\n']
        (self.root / 'reference').write_text(''.join(self.rows))

    def invoke(self, mode, *args):
        return subprocess.run(
            [sys.executable, SUPERVISOR, self.root / mode, '--julia', self.julia, *args],
            env=dict(os.environ, APEX_FIXTURE=mode), capture_output=True, timeout=15)

    def supervise(self, *args, mode='new run', success=True):
        directory = self.root / mode
        result = self.invoke(mode, *args)
        output = directory / 'result.log'
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(output.read_bytes(), (self.root / 'reference').read_bytes())
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())
        calls = directory / 'calls'
        return calls.read_text().splitlines() if calls.exists() else []

    def reject_resume(self, *args, mode='new run'):
        def files():
            return {p: os.readlink(p) if p.is_symlink() else p.read_bytes()
                    for p in (self.root / mode).iterdir()}

        before = files()
        result = self.invoke(mode, '--resume', *args)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b'')
        self.assertNotIn(b'Traceback', result.stderr)
        self.assertEqual(files(), before)

    def test_one_clean_attempt_with_a_nondefault_interval(self):
        self.assertEqual(self.supervise('--interval', '5', '--max-restarts', '0'), ['0 0'])
        directory = self.root / 'new run'
        self.assertTrue((directory / 'checkpoint-15.jls').is_file())
        self.assertEqual((directory / 'attempt-1.log').read_bytes(),
                         (directory / 'result.log').read_bytes())

    def test_rollback_replaces_partial_batch_and_keeps_attempt_logs(self):
        self.assertEqual(self.supervise('--crash-after', '149'), ['0 149', '8 0'])
        directory = self.root / 'new run'
        self.assertEqual((directory / 'attempt-1.log').read_text(), ''.join(self.rows[:149]))
        self.assertEqual((directory / 'attempt-2.log').read_text(), ''.join(self.rows[128:]))
        self.assertTrue((directory / 'attempt-1.err').is_file())

    def test_exit_before_publication_then_signal_during_write(self):
        # Update 128 was printed but only batch 4 had been published.
        # A later SIGKILL leaves a partial line after the batch 8 file.
        calls = self.supervise('--crash-after', '128', '--max-restarts', '2', mode='kill')
        self.assertEqual(calls, ['0 128', '4 0', '8 0'])
        self.assertFalse((self.root / 'kill/attempt-2.log').read_bytes().endswith(b'\n'))

    def test_restart_before_first_checkpoint(self):
        self.assertEqual(self.supervise('--interval', '12', '--crash-after', '5'), ['0 5', '0 0'])

    def test_shorter_retry_cannot_hide_an_earlier_divergence(self):
        # Attempt 2 never reaches update 141. Attempt 3 must still match attempt 1.
        self.assertEqual(self.supervise('--crash-after', '149', mode='short_retry', success=False),
                         ['0 149', '8 0', '8 0'])

    def test_resume_inherits_interval_and_keeps_the_original_log(self):
        self.supervise('--interval', '5', '--crash-after', '149', '--max-restarts', '0',
                       success=False)
        first = self.root / 'new run/attempt-1.log'
        original = first.read_bytes()
        self.reject_resume('--interval', '4')
        self.reject_resume('--crash-after', '150')
        self.assertEqual(self.supervise('--resume'), ['0 149', '5 0'])
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual((first.parent / 'attempt-2.log').read_text(), ''.join(self.rows[80:]))
        self.assertTrue((first.parent / 'checkpoint-15.jls').is_file())
        self.reject_resume()  # A prior successful publication is final.

    def test_resume_reconstructs_multiple_attempts_and_gets_its_own_budget(self):
        self.supervise('--crash-after', '128', '--max-restarts', '0', mode='kill', success=False)
        # Launch 2 is killed with a partial trace row, after publishing batch 8.
        calls = self.supervise('--resume', '--max-restarts', '1', mode='kill')
        self.assertEqual(calls, ['0 128', '4 0', '8 0'])
        self.assertFalse((self.root / 'kill/attempt-2.log').read_bytes().endswith(b'\n'))

    def test_repeated_resumes_compare_even_the_longest_uncommitted_tail(self):
        self.supervise('--crash-after', '149', '--max-restarts', '0', mode='short_retry',
                       success=False)
        self.supervise('--resume', '--max-restarts', '0', mode='short_retry', success=False)
        # Launch 2 stopped at 132. A divergence at 141 must still be detected.
        calls = self.supervise('--resume', mode='short_retry', success=False)
        self.assertEqual(calls, ['0 149', '8 0', '8 0'])
        self.reject_resume(mode='short_retry')

    def test_resume_compares_prior_final_report_even_without_a_clean_exit(self):
        self.supervise('--max-restarts', '0', mode='report_mismatch', success=False)
        result = self.invoke('report_mismatch', '--resume')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'replayed final report differs', result.stderr)
        self.assertFalse((self.root / 'report_mismatch/result.log').exists())

    def test_resume_before_first_checkpoint_and_with_an_unopened_attempt(self):
        self.supervise('--crash-after', '17', '--max-restarts', '0', success=False)
        history = self.root / 'new run/run.json'
        record = json.loads(history.read_bytes())
        # Reserve attempt 2 without ever opening its output files.
        record['attempts'].append({'start': 0})
        history.write_text(json.dumps(record))
        self.assertEqual(self.supervise('--resume'), ['0 17', '0 0'])
        self.assertFalse((history.parent / 'attempt-2.log').exists())
        self.assertEqual((history.parent / 'attempt-3.log').read_text(), ''.join(self.rows))

    def test_resume_rejects_missing_or_changed_history_before_launch(self):
        self.supervise('--crash-after', '149', '--max-restarts', '0', success=False)
        directory = self.root / 'new run'
        history = directory / 'run.json'
        original = json.loads(history.read_bytes())
        for change in ({'format': 'unknown'}, {'interval': True}, {'source_sha256': 'different'},
                       {'platform': 'different'}, {'attempts': []}, {'attempts': [{'start': 4}]},
                       {'attempts': [dict(original['attempts'][0], end=4)]}):
            with self.subTest(change=change):
                history.write_text(json.dumps({**original, **change}))
                self.reject_resume()
        history.write_text(json.dumps(original))
        # A syntactically valid change to a committed row or a nonempty
        # checkpoint also has to fail, even if it will never be replayed.
        for name in ('attempt-1.log', 'checkpoint-4.jls', 'checkpoint-8.jls'):
            with self.subTest(name=name):
                path = directory / name
                data = path.read_bytes()
                path.write_bytes(data.replace(b'sha256=0', b'sha256=1', 1)
                                 if path.suffix == '.log' else b'wrong contents')
                self.reject_resume()
                path.write_bytes(data)
        history.unlink()
        self.reject_resume()

    def test_resume_refuses_unknown_and_nonprivate_files(self):
        self.supervise('--crash-after', '149', '--max-restarts', '0', success=False)
        directory = self.root / 'new run'
        for name in ('run.json', 'attempt-1.log', 'checkpoint-8.jls'):
            with self.subTest(name=name):
                path = directory / name
                path.chmod(0o640)
                self.reject_resume()
                path.chmod(0o600)
                saved = path.rename(self.root / name)
                path.symlink_to(saved)
                self.reject_resume()
                saved.replace(path)
        (directory / 'attempt-9.log').touch(mode=0o600)
        self.reject_resume()

    def test_invalid_unfinished_attempt_cannot_be_reopened(self):
        for mode, crash in (('early_publication', '128'), ('missing_latest', '149'),
                            ('ahead', '149'), ('truncated', '149')):
            with self.subTest(mode=mode):
                self.supervise('--crash-after', crash, mode=mode, success=False)
                self.reject_resume(mode=mode)

    @unittest.skipUnless(sys.platform == 'linux', 'uses the Linux worker guard')
    def test_sigkill_supervisor_then_resume_after_guard_releases_lock(self):
        import fcntl
        mode = 'supervisor_kill'
        directory = self.root / mode
        command = [sys.executable, SUPERVISOR, directory, '--julia', self.julia]
        with subprocess.Popen(command, env=dict(os.environ, APEX_FIXTURE=mode),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
            try:
                deadline = time.monotonic() + 10
                while not (directory / 'ready').exists():
                    self.assertIsNone(proc.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
                self.reject_resume(mode=mode)  # Initial supervisor still owns the lock.
            finally:
                if proc.poll() is None:
                    proc.kill()
                self.assertEqual(proc.wait(timeout=10), -signal.SIGKILL)
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            deadline = time.monotonic() + 10
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
        finally:
            os.close(fd)
        self.assertEqual(self.supervise('--resume', mode=mode), ['0 0', '8 0'])
        first = directory / 'attempt-1.log'
        self.assertEqual(first.read_text(), ''.join(self.rows[:149]) + self.rows[149][:24])

    def test_user_cancellation_stops_without_retrying(self):
        directory = self.root / 'cancel'
        command = [sys.executable, SUPERVISOR, directory, '--julia', self.julia]
        with subprocess.Popen(command, env=dict(os.environ, APEX_FIXTURE='cancel'),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                deadline = time.monotonic() + 10
                while not (directory / 'ready').is_file():
                    self.assertIsNone(proc.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
                proc.terminate()
                stdout, _ = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 143)
                self.assertEqual(stdout, b'')
            finally:
                if proc.poll() is None:
                    proc.kill()
        self.assertEqual((directory / 'calls').read_text().splitlines(), ['0 0'])
        self.assertFalse((directory / 'result.log').exists())

    def test_ordinary_error_and_exhausted_budget_leave_no_result(self):
        self.assertEqual(self.supervise(mode='error', success=False), ['0 0'])
        self.assertIn('learner failed', (self.root / 'error/attempt-1.err').read_text())
        self.assertEqual(self.supervise(mode='unexpected_exit', success=False), ['0 0'])
        self.assertEqual(self.supervise('--max-restarts', '1', mode='repeat', success=False),
                         ['0 0', '0 0'])
        self.assertEqual(self.supervise('--crash-after', '149', '--max-restarts', '0',
                                        success=False), ['0 149'])

    def test_bad_checkpoint_prefix_or_divergent_replayed_update(self):
        self.assertEqual(self.supervise('--crash-after', '149', mode='truncated', success=False),
                         ['0 149'])
        self.assertEqual(self.supervise('--crash-after', '149', mode='diverge', success=False),
                         ['0 149', '8 0'])

    def test_invalid_checkpoint_history_stops_before_another_launch(self):
        for mode in ('missing_earlier', 'empty', 'ahead'):
            with self.subTest(mode=mode):
                self.assertEqual(self.supervise('--crash-after', '149', mode=mode,
                                                success=False), ['0 149'])
        self.assertEqual(self.supervise('--crash-after', '149', mode='lost_after_resume',
                                        success=False), ['0 149', '8 0'])

    def test_injected_exit_precedes_same_update_checkpoint(self):
        self.assertEqual(self.supervise('--crash-after', '128', mode='early_publication',
                                        success=False), ['0 128'])

    def test_injected_exit_requires_all_previously_scheduled_checkpoints(self):
        self.assertEqual(self.supervise('--crash-after', '149', mode='missing_latest',
                                        success=False), ['0 149'])

    def test_clean_exit_cannot_publish_invalid_output(self):
        for mode in ('skip', 'wrong_totals', 'wrong_value', 'incomplete', 'missing_file'):
            with self.subTest(mode=mode):
                self.assertEqual(self.supervise(mode=mode, success=False), ['0 0'])

    def test_reject_invalid_options_and_existing_directory_before_launch(self):
        for args in (('--interval', '0'), ('--interval', '16'), ('--max-restarts', '-1'),
                     ('--crash-after', '0'), ('--crash-after', '256')):
            with self.subTest(args=args):
                self.assertEqual(self.supervise(*args, success=False), [])
                self.assertFalse((self.root / 'new run').exists())
        directory = self.root / 'new run'
        directory.mkdir(mode=0o700)
        saved = directory / 'checkpoint-4.jls'
        saved.write_bytes(b'existing checkpoint')
        self.assertEqual(self.supervise(success=False), [])
        self.assertEqual(saved.read_bytes(), b'existing checkpoint')


if __name__ == '__main__':
    unittest.main()
