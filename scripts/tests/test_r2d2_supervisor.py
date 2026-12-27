"""Exercise the restart protocol with a short-lived process in place of Julia."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
SUPERVISOR = ROOT / 'scripts/r2d2_supervisor.py'
ARCHIVE = ROOT / 'evidence/rl-r2d2/stream.txt'

LEARNER = r"""#!/usr/bin/env python3
import os
from pathlib import Path
import signal
import subprocess
import sys

directory = Path(sys.argv[-4])
interval, start, crash = map(int, sys.argv[-3:])
root = Path(__file__).parent
mode = os.environ['FIXTURE_MODE']
with (root / 'calls').open('a') as f:
    print(start, crash, file=f)
if mode == 'error':
    print('learner failed', file=sys.stderr)
    sys.exit(1)
if mode == 'interrupt':
    os.kill(os.getpid(), signal.SIGINT)
if mode == 'wait':
    (root / 'ready').touch()
    signal.pause()
if mode == 'detached':
    pidfile, marker = root / 'worker.pid', root / 'survived'
    if start == 0:
        # Like Julia's local workers, this child has its own process group.
        script = 'import sys, time, pathlib; time.sleep(2); pathlib.Path(sys.argv[1]).touch()'
        worker = subprocess.Popen([sys.executable, '-c', script, marker], start_new_session=True,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
        pidfile.write_text(str(worker.pid))
    elif (Path('/proc') / pidfile.read_text()).exists() or marker.exists():
        sys.exit('worker from the previous attempt was not reaped')

lines = (root / 'reference').read_text().splitlines()
if start == 0:
    print(lines[0])
else:
    assert (directory / f'checkpoint-{start}.jls').read_text() == str(start)
for batch in range(start + 1, 21):
    line = lines[batch]
    if mode == 'duplicate' and batch == 4:
        line = lines[3]
    if mode == 'missing_field' and batch == 5:
        line = 'arrival=5 actor='
    if mode == 'stale_version' and batch == 8:
        line = line.replace('policy_version=50', 'policy_version=70')
    if batch == crash and batch % interval:
        # A speculative row must be replaced by the replayed batch.
        line = line.split('mean_return=')[0] + 'mean_return=0.0000'
    if mode == 'truncated' and batch == crash:
        print(line[:22], end='', flush=True)
    else:
        print(line, flush=True)
    if batch < 20 and batch % interval == 0:
        with (directory / f'checkpoint-{batch}.jls').open('x') as f:
            f.write(str(batch))
    if batch == crash or mode == 'repeat':
        sys.exit(86)
    if mode == 'detached' and batch == 5:
        os.kill(os.getpid(), signal.SIGKILL)
    if mode == 'kill' and start == 5 and batch == 13:
        os.kill(os.getpid(), signal.SIGKILL)
if mode == 'bad_totals':
    lines[21] = 'workers='
if mode != 'incomplete':
    print(*lines[21:], sep='\n')
"""


@unittest.skipUnless(os.name == 'posix', 'uses an executable fixture and POSIX signals')
class SupervisorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / 'new run'
        self.julia = self.root / 'fake julia'
        self.julia.write_text(LEARNER)
        self.julia.chmod(0o700)
        self.rows = ARCHIVE.read_bytes().splitlines(keepends=True)[3:27]
        (self.root / 'reference').write_bytes(b''.join(self.rows))

    def supervise(self, *args, mode='', success=True):
        result = subprocess.run(
            [sys.executable, SUPERVISOR, self.run_dir, '--julia', self.julia, *args],
            env=dict(os.environ, FIXTURE_MODE=mode), capture_output=True, timeout=15)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, b''.join(self.rows))
            self.assertEqual((self.run_dir / 'training.log').read_bytes(), result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((self.run_dir / 'training.log').exists())
        calls = self.root / 'calls'
        return calls.read_text().splitlines() if calls.exists() else []

    def test_uninterrupted_training_needs_no_restarts(self):
        self.assertEqual(self.supervise('--max-restarts', '0'), ['0 0'])
        self.assertEqual((self.run_dir / 'attempt-1.log').read_bytes(), b''.join(self.rows))

    def test_resume_from_each_latest_checkpoint_and_discard_uncommitted_output(self):
        calls = self.supervise('--interval', '5', '--crash-after', '8',
                               '--max-restarts', '2', mode='kill')
        self.assertEqual(calls, ['0 8', '5 0', '10 0'])
        first = (self.run_dir / 'attempt-1.log').read_bytes()
        self.assertTrue(first.endswith(b'mean_return=0.0000\n'))
        self.assertEqual((self.run_dir / 'attempt-2.log').read_bytes(), b''.join(self.rows[6:14]))
        self.assertEqual((self.run_dir / 'attempt-3.log').read_bytes(), b''.join(self.rows[11:]))

    def test_loss_before_first_checkpoint_restarts_from_zero(self):
        self.assertEqual(self.supervise('--interval', '12', '--crash-after', '3'), ['0 3', '0 0'])

    @unittest.skipUnless(sys.platform == 'linux' and Path('/proc/self').exists(),
                         'checks Linux subreaper cleanup')
    def test_detached_worker_reaped_before_new_learner_starts(self):
        self.assertEqual(self.supervise(mode='detached'), ['0 0', '5 0'])
        self.assertFalse((self.root / 'survived').exists())

    def test_truncated_checkpoint_row_stops_recovery(self):
        calls = self.supervise('--crash-after', '5', mode='truncated', success=False)
        self.assertEqual(calls, ['0 5'])
        self.assertTrue((self.run_dir / 'checkpoint-5.jls').is_file())

    def test_resumed_batch_must_match_original_dispatch_version(self):
        calls = self.supervise('--crash-after', '5', mode='stale_version', success=False)
        self.assertEqual(calls, ['0 5', '5 0'])

    def test_restart_budget_is_finite(self):
        calls = self.supervise('--max-restarts', '1', mode='repeat', success=False)
        self.assertEqual(calls, ['0 0', '0 0'])

    def test_stopping_the_supervisor_does_not_launch_another_learner(self):
        command = [sys.executable, SUPERVISOR, self.run_dir, '--julia', self.julia]
        with subprocess.Popen(command, env=dict(os.environ, FIXTURE_MODE='wait'),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                deadline = time.monotonic() + 10
                while not (self.root / 'ready').exists():
                    self.assertIsNone(proc.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
                proc.terminate()
                stdout, _ = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 143)
                self.assertEqual(stdout, b'')
            finally:
                if proc.poll() is None:
                    proc.terminate()
        self.assertEqual((self.root / 'calls').read_text().splitlines(), ['0 0'])
        self.assertFalse((self.run_dir / 'training.log').exists())

    def test_application_errors_interrupts_and_invalid_success_logs_are_final(self):
        for mode in ('error', 'interrupt', 'duplicate', 'incomplete', 'bad_totals', 'missing_field'):
            with self.subTest(mode=mode):
                self.run_dir = self.root / mode
                self.assertEqual(self.supervise(mode=mode, success=False), ['0 0'])
                if mode == 'error':
                    self.assertEqual((self.run_dir / 'attempt-1.err').read_text(), 'learner failed\n')
                (self.root / 'calls').unlink()

    def test_reject_invalid_options_and_existing_directory_before_launch(self):
        for args in (('--interval', '0'), ('--interval', '20'), ('--max-restarts', '-1'),
                     ('--crash-after', '0'), ('--crash-after', '20')):
            with self.subTest(args=args):
                self.assertEqual(self.supervise(*args, success=False), [])
                self.assertFalse(self.run_dir.exists())
        self.run_dir.mkdir()
        saved = self.run_dir / 'checkpoint-5.jls'
        saved.write_bytes(b'existing checkpoint')
        self.assertEqual(self.supervise(success=False), [])
        self.assertEqual(saved.read_bytes(), b'existing checkpoint')


if __name__ == '__main__':
    unittest.main()
