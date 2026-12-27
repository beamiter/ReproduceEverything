"""Audit real supervisor histories produced by a small, Julia-free learner."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import test_apex_supervisor as fixture
else:
    import test_apex_supervisor as fixture


AUDIT = fixture.SUPERVISOR.with_name('apex_audit.py')


@unittest.skipUnless(os.name == 'posix', 'uses private run directories and executable fixtures')
class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.julia, self.rows = fixture.setup_learner(self.root)
        self.reference = self.root / 'reference'
        self.directory = self.root / 'test run'
        self.history = self.directory / 'run.json'
        self.result = self.directory / 'result.log'

    def supervise(self, *options, mode='normal', code=0):
        process = subprocess.run(
            [sys.executable, fixture.SUPERVISOR, self.directory, '--julia', self.julia, *options],
            env=dict(os.environ, APEX_FIXTURE=mode), capture_output=True, timeout=15)
        self.assertEqual(process.returncode, code, process.stderr)

    def snapshot(self):
        def info(path):
            st = path.lstat()
            return st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_mode

        return [(p, info(p)) for p in sorted(self.root.rglob('*'))]

    def audit(self, *options, ok=True):
        before = self.snapshot()
        process = subprocess.run([sys.executable, AUDIT, self.directory, '--json', *options],
                                 cwd=self.root, env=dict(os.environ, JULIA=str(self.root / 'absent')),
                                 text=True, capture_output=True, timeout=10)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(process.returncode, 0 if ok else 1, process.stdout + process.stderr)
        self.assertEqual(process.stderr, '')
        report = json.loads(process.stdout)
        self.assertIs(report['ok'], ok)
        return report

    def test_completed_run_in_a_read_only_directory(self):
        self.supervise('--crash-after', '149')
        self.directory.chmod(0o500)
        self.addCleanup(self.directory.chmod, 0o700)
        for path in self.directory.iterdir():
            path.chmod(0o400)
        report = self.audit('--reference', self.reference, '--require-complete')
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(report['observed_updates'], 256)
        self.assertEqual(report['replayed_updates'], 21)
        self.assertEqual(report['recorded_checkpoints'], 3)
        self.assertEqual(report['attempts'][1]['resume_at'], 129)
        self.assertEqual(report['trace_sha256'], sha256(self.reference.read_bytes()).hexdigest())
        self.assertEqual(report['reference'], dict(matching_rows=258, sha256=report['trace_sha256']))
        self.assertIsNone(report['resume_at'])
        text = subprocess.check_output([sys.executable, AUDIT, self.directory], text=True)
        self.assertIn('status=complete attempts=2 observed_updates=256/256 replayed_updates=21', text)

    def test_interrupted_run_uses_the_longest_observed_prefix(self):
        self.supervise('--crash-after', '149', '--max-restarts', '1', mode='short_retry', code=1)
        # The second attempt only reaches 132. The first observed 149, but
        # the supervisor can only recover the first 128 from checkpoints.
        report = self.audit('--reference', self.reference)
        self.assertEqual(report['status'], 'interrupted')
        self.assertEqual(report['reference']['matching_rows'], 149)
        self.assertEqual(report['observed_updates'], 149)
        self.assertEqual(report['replayed_updates'], 4)
        self.assertEqual(report['resume_at'], 129)
        self.assertIsNone(report['trace_sha256'])
        self.assertEqual(self.audit('--require-complete', ok=False)['status'], 'interrupted')
        self.rows[140] = 'update=141 sha256=' + 'b' * 64 + '\n'
        self.reference.write_text(''.join(self.rows))
        self.assertIn('141', self.audit('--reference', self.reference, ok=False)['error'])

    def test_unrecorded_attempt_checks_payload_and_ignores_partial_last_row(self):
        self.supervise('--crash-after', '149', '--max-restarts', '0', code=1)
        record = json.loads(self.history.read_bytes())
        record['attempts'] = [{'start': 0}]
        self.history.write_text(json.dumps(record))
        with (self.directory / 'attempt-1.log').open('a') as stream:
            stream.write(self.rows[149][:20])
        report = self.audit()
        self.assertEqual(report['checkpoint_count'], 2)
        self.assertEqual(report['recorded_checkpoints'], 0)
        self.assertFalse(report['attempts'][0]['recorded'])
        self.assertEqual(report['observed_updates'], 149)
        path = self.directory / 'checkpoint-8.jls'
        original = path.read_bytes()
        path.write_bytes(original[:-1] + b'9')
        self.assertIn('payload', self.audit(ok=False)['error'])
        path.write_bytes(original.replace(b'1.12.6', b'1.12.7'))
        self.assertIn('header', self.audit(ok=False)['error'])

    def test_no_checkpoint_and_an_unopened_reservation(self):
        self.supervise('--crash-after', '5', '--max-restarts', '0', code=1)
        record = json.loads(self.history.read_bytes())
        record['attempts'].append({'start': 0})
        self.history.write_text(json.dumps(record))
        report = self.audit()
        self.assertEqual(report['checkpoint_count'], 0)
        self.assertEqual(report['observed_updates'], 5)
        self.assertEqual(report['attempts'][1]['updates'], 0)
        self.assertEqual(report['resume_at'], 1)

    def test_changed_replay_fails_even_when_the_file_hash_was_updated(self):
        self.supervise('--crash-after', '149')
        path = self.directory / 'attempt-2.log'
        data = path.read_bytes().replace(b'update=141 sha256=0', b'update=141 sha256=b')
        path.write_bytes(data)
        self.assertIn('141', self.audit(ok=False)['error'])
        record = json.loads(self.history.read_bytes())
        record['attempts'][1]['trace_sha256'] = sha256(data).hexdigest()
        self.history.write_text(json.dumps(record))
        self.assertIn('141', self.audit(ok=False)['error'])

    def test_result_requires_a_recorded_complete_final_attempt(self):
        self.supervise()
        original = self.result.read_bytes()
        self.result.write_bytes(original[:-2] + b'a\n')
        self.assertIn('final report', self.audit(ok=False)['error'])
        self.result.write_bytes(original)
        # The published output cannot supply a missing row in the source log.
        record = json.loads(self.history.read_bytes())
        log = self.directory / 'attempt-1.log'
        truncated = b''.join(original.splitlines(keepends=True)[:-1])
        log.write_bytes(truncated)
        record['attempts'][0]['trace_sha256'] = sha256(truncated).hexdigest()
        self.history.write_text(json.dumps(record))
        self.assertIn('trace length', self.audit(ok=False)['error'])
        log.write_bytes(original)
        record['attempts'] = [{'start': 0}]
        self.history.write_text(json.dumps(record))
        self.assertIn('final attempt', self.audit(ok=False)['error'])
        self.result.unlink()
        self.assertEqual(self.audit()['status'], 'interrupted')

    def test_refuses_live_run_symlink_or_changed_checkpoint(self):
        import fcntl
        self.assertEqual(self.audit(ok=False)['status'], 'invalid')
        self.supervise()
        fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.assertIn('in use', self.audit(ok=False)['error'])
        finally:
            os.close(fd)
        saved = self.result.rename(self.root / 'saved')
        self.result.symlink_to(saved)
        self.assertIn('private regular file', self.audit(ok=False)['error'])
        saved.replace(self.result)
        (self.directory / 'checkpoint-8.jls').write_bytes(
            (self.directory / 'checkpoint-4.jls').read_bytes())
        self.assertIn('recorded history', self.audit(ok=False)['error'])

    def test_reference_is_always_parsed_to_completion(self):
        self.supervise('--crash-after', '5', '--max-restarts', '0', code=1)
        self.reference.write_text(''.join(self.rows[:5]))
        self.assertIn('trace length', self.audit('--reference', self.reference, ok=False)['error'])
        self.assertIn('regular reference', self.audit('--reference', self.root, ok=False)['error'])


if __name__ == '__main__':
    unittest.main()
