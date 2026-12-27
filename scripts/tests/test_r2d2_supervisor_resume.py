"""Reopen an interrupted run in a new supervisor process without starting Julia."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

if __package__:
    from . import test_r2d2_supervisor as fixture, test_r2d2_watchdog as watched
else:
    import test_r2d2_supervisor as fixture
    import test_r2d2_watchdog as watched


@unittest.skipUnless(os.name == 'posix', 'uses executable fixtures and directory locks')
class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / 'new run'
        self.julia = self.root / 'fake julia'
        self.julia.write_text(fixture.LEARNER)
        self.julia.chmod(0o700)
        self.rows = fixture.ARCHIVE.read_bytes().splitlines(keepends=True)[3:27]
        (self.root / 'reference').write_bytes(b''.join(self.rows))

    def command(self, *args):
        return [sys.executable, fixture.SUPERVISOR, self.directory, '--julia', self.julia, *args]

    def supervise(self, *args, mode='', success=False, umask=-1):
        result = subprocess.run(self.command(*args), env=dict(os.environ, FIXTURE_MODE=mode),
                                capture_output=True, timeout=15, umask=umask)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, b''.join(self.rows))
            self.assertEqual((self.directory / 'training.log').read_bytes(), result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b'')
            self.assertNotIn(b'Traceback', result.stderr)
        calls = self.root / 'calls'
        return calls.read_text().splitlines() if calls.exists() else []

    def interrupt(self, *args, mode=''):
        self.supervise('--crash-after', '8', '--max-restarts', '0', *args, mode=mode)
        self.assertTrue((self.directory / 'attempt-1.log').exists())
        self.assertFalse((self.directory / 'training.log').exists())

    def reject(self, *args):
        # A refusal must preserve all evidence and not launch a new learner.
        def files():
            return {p: os.readlink(p) if p.is_symlink() else p.read_bytes()
                    for p in self.root.rglob('*') if p.is_symlink() or p.is_file()}
        before = files()
        self.supervise('--resume', *args)
        self.assertEqual(files(), before)

    def test_inherit_interval_and_ignore_a_truncated_uncommitted_row(self):
        self.interrupt('--interval', '6', mode='truncated')
        first = self.directory / 'attempt-1.log'
        original = first.read_bytes()
        self.assertFalse(original.endswith(b'\n'))
        self.assertEqual(self.supervise('--resume', success=True), ['0 8', '6 0'])
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual((self.directory / 'attempt-2.log').read_bytes(), b''.join(self.rows[7:]))
        self.assertEqual(sorted(p.name for p in self.directory.glob('checkpoint-*')),
                         ['checkpoint-12.jls', 'checkpoint-18.jls', 'checkpoint-6.jls'])
        self.reject()

    def test_loss_before_first_checkpoint(self):
        self.interrupt('--interval', '12')
        self.assertEqual(self.supervise('--resume', '--max-restarts', '0', success=True),
                         ['0 8', '0 0'])

    def test_two_resumptions_reconstruct_only_committed_rows(self):
        self.interrupt()
        # The second learner starts at batch 6 and is killed after batch 13.
        calls = self.supervise('--resume', '--max-restarts', '0', mode='kill')
        self.assertEqual(calls, ['0 8', '5 0'])
        second = self.directory / 'attempt-2.log'
        self.assertEqual(second.read_bytes(), b''.join(self.rows[6:14]))
        self.assertEqual(self.supervise('--resume', success=True), calls + ['10 0'])
        self.assertEqual(second.read_bytes(), b''.join(self.rows[6:14]))
        self.assertEqual((self.directory / 'attempt-3.log').read_bytes(), b''.join(self.rows[11:]))

    def test_new_invocation_has_its_own_restart_budget(self):
        self.interrupt()
        self.assertEqual(self.supervise('--resume', '--max-restarts', '1', mode='kill', success=True),
                         ['0 8', '5 0', '10 0'])

    def test_missing_intermediate_checkpoint_is_not_silently_skipped(self):
        self.interrupt('--interval', '3')
        (self.directory / 'checkpoint-3.jls').unlink()
        self.assertTrue((self.directory / 'checkpoint-6.jls').exists())
        self.reject()

    def test_interrupted_reservation_never_reuses_an_attempt_number(self):
        self.interrupt()
        # Simulate dying between publication of run.json and opening the
        # second learner's progress and output files.
        path = self.directory / 'run.json'
        metadata = json.loads(path.read_text())
        metadata['attempts'].append({'start': 5, 'watchdog': True})
        path.write_text(json.dumps(metadata))
        self.assertEqual(self.supervise('--resume', success=True), ['0 8', '5 0'])
        self.assertFalse(any(self.directory.glob('attempt-2.*')))
        self.assertEqual((self.directory / 'attempt-3.log').read_bytes(), b''.join(self.rows[6:]))

    def test_group_writable_shell_umask_still_produces_a_private_run(self):
        self.julia.write_text(watched.LEARNER)
        self.supervise('--stall-timeout', '5', '--crash-after', '8', '--max-restarts', '0',
                       umask=0o002)
        for path in self.directory.iterdir():
            self.assertEqual(path.stat().st_mode & 0o022, 0, path)
        self.assertEqual(self.supervise('--resume', '--stall-timeout', '5', success=True,
                                        umask=0o002), ['1 0 0', '2 5 0'])

    def test_progress_validation_and_continuous_attempt_numbers(self):
        self.julia.write_text(watched.LEARNER)
        self.interrupt('--stall-timeout', '5')
        progress = self.directory / 'attempt-1.progress'
        original = progress.read_bytes()
        progress.write_bytes(b'1\n2\n3\n4\n5')
        self.reject('--stall-timeout', '5')
        progress.write_bytes(original)
        self.assertEqual(self.supervise('--resume', '--stall-timeout', '5', success=True),
                         ['1 0 0', '2 5 0'])
        self.assertEqual((self.directory / 'attempt-2.progress').read_text().splitlines(),
                         list(map(str, range(6, 21))))

    def test_invalid_options_and_inconsistent_history_are_rejected_before_launch(self):
        self.interrupt()
        for options in (('--interval', '6'), ('--crash-after', '9'),
                        ('--stall-after', '9', '--stall-timeout', '5')):
            with self.subTest(options=options):
                self.reject(*options)
        log = self.directory / 'attempt-1.log'
        log.write_bytes(log.read_bytes().replace(b'arrival=4 ', b'arrival=3 '))
        self.reject()

    def test_only_private_directories_with_valid_metadata_can_be_reopened(self):
        self.interrupt()
        self.directory.chmod(0o750)
        self.reject()
        self.directory.chmod(0o700)
        metadata = self.directory / 'run.json'
        metadata.write_bytes(b'{"interval":')
        self.reject()
        metadata.unlink()
        self.reject()

    def test_local_resume_rechecks_the_original_learner_identity(self):
        self.interrupt()
        metadata = self.directory / 'run.json'
        record = json.loads(metadata.read_text())
        for field in ('source_sha256', 'platform'):
            with self.subTest(field=field):
                metadata.write_text(json.dumps({**record, field: 'different'}))
                self.reject()

    def test_do_not_follow_symlinks_into_other_runs(self):
        self.interrupt()
        for name in ('run.json', 'attempt-1.log', 'checkpoint-5.jls'):
            with self.subTest(name=name):
                file = self.directory / name
                saved = file.rename(self.root / name)
                file.symlink_to(saved)
                self.reject()
                saved.replace(file)
        original = self.directory
        self.directory = self.root / 'alias'
        self.directory.symlink_to(original, target_is_directory=True)
        self.reject()

    def test_live_supervisor_excludes_another_writer(self):
        with subprocess.Popen(self.command(), env=dict(os.environ, FIXTURE_MODE='wait'),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
            try:
                deadline = time.monotonic() + 10
                while not (self.root / 'ready').exists():
                    self.assertIsNone(proc.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
                self.reject()
                self.assertIsNone(proc.poll())
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
        self.assertEqual(self.supervise('--resume', success=True), ['0 0', '0 0'])


if __name__ == '__main__':
    unittest.main()
