"""Check the cue learner's progress protocol without running Julia."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SUPERVISOR = ROOT / 'scripts/r2d2_supervisor.py'
ARCHIVE = ROOT / 'evidence/rl-r2d2/stream.txt'

LEARNER = r"""#!/usr/bin/env python3
import os
from pathlib import Path
import signal
import sys
import time

directory = Path(sys.argv[-6])
interval, start, crash, attempt, stall = map(int, sys.argv[-5:])
root = Path(__file__).parent
mode = os.environ['FIXTURE_MODE']
progress = directory / f'attempt-{attempt}.progress'
assert progress.read_bytes() == b''
with (root / 'calls').open('a') as stream:
    print(attempt, start, stall, file=stream)

if mode == 'startup' and attempt == 1:
    time.sleep(3)
    sys.exit('startup timeout did not fire')
if mode == 'steady':
    # Startup may take longer than the normal inter-batch deadline.
    time.sleep(0.9)
if mode == 'interrupt':
    os.kill(os.getpid(), signal.SIGINT)

lines = (root / 'reference').read_text().splitlines()
if start:
    assert (directory / f'checkpoint-{start}.jls').read_text() == str(start)
else:
    print(lines[0])
for batch in range(start + 1, 21):
    print(lines[batch], flush=True)
    with progress.open('a') as stream:
        if mode == 'duplicate' and batch == 3:
            print(2, file=stream)
        if not ((mode == 'missing' and batch == 4) or (mode == 'ahead' and batch == 5)):
            print(batch, end='' if mode == 'incomplete' and batch == 20 else '\n', file=stream)
    if batch < 20 and batch % interval == 0:
        with (directory / f'checkpoint-{batch}.jls').open('x') as stream:
            print(batch, end='', file=stream)
    if batch == stall:
        # The next report has no newline. Neither it nor unrelated
        # log output can count as the ninth completed batch.
        with progress.open('a') as stream:
            print(batch + 1, end='', file=stream)
        for _ in range(60):
            print('waiting', flush=True)
            print('retrying', file=sys.stderr, flush=True)
            time.sleep(0.04)
        sys.exit('training timeout did not fire')
    if mode == 'steady' and batch <= 8:
        time.sleep(0.2)
    if mode == 'exhaust' and start and batch == start + 1:
        time.sleep(2)
        sys.exit('training timeout did not fire')
    if batch == crash:
        sys.exit(86)
print(*lines[21:], sep='\n')
"""


@unittest.skipUnless(os.name == 'posix', 'uses an executable fixture and POSIX signals')
class WatchdogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / 'training'
        self.julia = self.root / 'learner'
        self.julia.write_text(LEARNER)
        self.julia.chmod(0o700)
        self.reference = b''.join(ARCHIVE.read_bytes().splitlines(keepends=True)[3:27])
        (self.root / 'reference').write_bytes(self.reference)

    def supervise(self, *options, mode='', success=True):
        result = subprocess.run(
            [sys.executable, SUPERVISOR, self.directory, '--julia', self.julia, *options],
            env=dict(os.environ, FIXTURE_MODE=mode), capture_output=True, timeout=15)
        self.stderr = result.stderr
        log = self.directory / 'training.log'
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, self.reference)
            self.assertEqual(log.read_bytes(), self.reference)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(log.exists())
        calls = self.root / 'calls'
        return calls.read_text().splitlines() if calls.exists() else []

    def test_log_noise_cannot_prevent_timeout_and_rollback(self):
        calls = self.supervise('--stall-timeout', '0.5', '--startup-timeout', '3',
                               '--stall-after', '8', '--interval', '5')
        self.assertEqual(calls, ['1 0 8', '2 5 0'])
        self.assertIn('waiting', (self.directory / 'attempt-1.log').read_text())
        self.assertIn(b'timeout=stall completed=8', self.stderr)
        progress = self.directory / 'attempt-2.progress'
        self.assertEqual(progress.read_text().splitlines(), list(map(str, range(6, 21))))

    def test_startup_deadline_applies_before_first_completed_batch(self):
        calls = self.supervise('--startup-timeout', '1', '--stall-timeout', '4', mode='startup')
        self.assertEqual(calls, ['1 0 0', '2 0 0'])
        self.assertIn(b'timeout=startup completed=0', self.stderr)
        self.assertEqual((self.directory / 'attempt-1.progress').read_bytes(), b'')

    def test_steady_progress_outlives_both_deadlines(self):
        calls = self.supervise('--startup-timeout', '2', '--stall-timeout', '0.65',
                               '--max-restarts', '0', mode='steady')
        self.assertEqual(calls, ['1 0 0'])

    def test_crashes_and_stalls_share_one_restart_budget(self):
        calls = self.supervise('--stall-timeout', '0.5', '--max-restarts', '1',
                               '--crash-after', '5', mode='exhaust', success=False)
        self.assertEqual(calls, ['1 0 0', '2 5 0'])
        self.assertIn(b'timeout=stall completed=6', self.stderr)
        self.assertIn(b'restart limit reached after learner exit timeout', self.stderr)

    def test_invalid_progress_rejects_even_a_successful_training_log(self):
        for mode in ('duplicate', 'missing', 'incomplete'):
            with self.subTest(mode=mode):
                self.directory = self.root / mode
                calls = self.supervise('--stall-timeout', '1', mode=mode, success=False)
                self.assertEqual(calls, ['1 0 0'])
                (self.root / 'calls').unlink()

    def test_restart_rejects_a_checkpoint_ahead_of_completed_updates(self):
        calls = self.supervise('--stall-timeout', '1', '--crash-after', '5',
                               mode='ahead', success=False)
        self.assertEqual(calls, ['1 0 0'])
        self.assertIn(b'checkpoint ahead of reported progress', self.stderr)

    def test_interrupt_is_not_a_timeout(self):
        calls = self.supervise('--stall-timeout', '1', mode='interrupt', success=False)
        self.assertEqual(calls, ['1 0 0'])
        self.assertNotIn(b'timeout=', self.stderr)

    def test_invalid_options_never_start_a_learner(self):
        for args in (('--startup-timeout', '2'), ('--stall-after', '1'),
                     ('--stall-timeout', '0'), ('--stall-timeout', 'nan'),
                     ('--stall-timeout', 'inf'), ('--stall-timeout', '1', '--startup-timeout', '-1'),
                     ('--stall-timeout', '1', '--startup-timeout', 'nan'),
                     ('--stall-timeout', '1', '--stall-after', '0'),
                     ('--stall-timeout', '1', '--stall-after', '20'),
                     ('--stall-timeout', '3600', '--stall-after', '1'),
                     ('--stall-timeout', '1', '--stall-after', '2', '--crash-after', '8')):
            with self.subTest(args=args):
                self.assertEqual(self.supervise(*args, success=False), [])
                self.assertFalse(self.directory.exists())


if __name__ == '__main__':
    unittest.main()
