"""Exercise Ape-X process recovery without launching Julia or installing Flux."""

import os
from pathlib import Path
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
    print(rows[-1])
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

    def supervise(self, *args, mode='new run', success=True):
        directory = self.root / mode
        result = subprocess.run(
            [sys.executable, SUPERVISOR, directory, '--julia', self.julia, *args],
            env=dict(os.environ, APEX_FIXTURE=mode), capture_output=True, timeout=15)
        output = directory / 'result.log'
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(output.read_bytes(), (self.root / 'reference').read_bytes())
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())
        calls = directory / 'calls'
        return calls.read_text().splitlines() if calls.exists() else []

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
