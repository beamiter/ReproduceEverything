"""Exercise trace-only review export and verification without Julia."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import test_apex_supervisor as fixture
else:
    import test_apex_supervisor as fixture


AUDIT = fixture.SUPERVISOR.with_name('apex_audit.py')


def encode(review):
    # Recompute the envelope independently. Semantic checks must still apply
    # to internally consistent but incorrect histories.
    def canonical(value):
        return (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()

    return canonical(dict(review=review, sha256=sha256(canonical(review)).hexdigest()))


@unittest.skipUnless(os.name == 'posix', 'export uses the supervisor directory lock')
class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.julia, self.rows = fixture.setup_learner(self.root)
        self.reference = self.root / 'reference'
        self.directory = self.root / 'private experiment'
        self.history = self.directory / 'run.json'
        self.bundle = self.root / 'review.json'

    def supervise(self, *options, mode='normal', code=0):
        process = subprocess.run(
            [sys.executable, fixture.SUPERVISOR, self.directory, '--julia', self.julia, *options],
            env=dict(os.environ, APEX_FIXTURE=mode), capture_output=True, timeout=15)
        self.assertEqual(process.returncode, code, process.stderr)

    def audit(self, *options, ok=True, script=AUDIT):
        def snapshot():
            return {path: path.lstat().st_ctime_ns
                    for path in [self.directory, *self.directory.rglob('*')] if path.exists()}

        before = snapshot()
        process = subprocess.run([sys.executable, script, '--json', *options], cwd=self.root,
                                 text=True, capture_output=True, timeout=10)
        self.assertEqual(snapshot(), before)
        self.assertEqual(process.returncode, 0 if ok else 1, process.stdout + process.stderr)
        self.assertFalse(process.stderr)
        report = json.loads(process.stdout)
        self.assertIs(report['ok'], ok)
        return report

    def test_review_needs_only_python_sources_and_the_bundle(self):
        self.supervise('--crash-after', '149')
        # Diagnostic files and arbitrary metadata must never be exported.
        (self.directory / 'attempt-1.err').write_text('private diagnostic')
        record = json.loads(self.history.read_bytes())
        record['private_note'] = str(self.directory)
        self.history.write_text(json.dumps(record))
        report = self.audit(self.directory, '--export', self.bundle, '--require-complete')
        data = self.bundle.read_bytes()
        self.assertEqual(report['bundle_sha256'], sha256(data).hexdigest())
        self.assertEqual(self.bundle.stat().st_mode & 0o077, 0)
        for token in (b'private', b'checkpoint', b'.jls', b'.err', b'Ape-X training',
                      str(self.root).encode(), record['source_sha256'].encode()):
            self.assertNotIn(token, data)
        other = self.root / 'second.json'
        self.audit(self.directory, '--export', other, '--reference', self.reference)
        self.assertEqual(other.read_bytes(), data)

        self.directory.rename(self.root / 'offline')
        detached = self.root / 'scripts'
        detached.mkdir()
        for path in AUDIT.parent.glob('*.py'):
            shutil.copyfile(path, detached / path.name)
        checked = self.audit('--bundle', self.bundle, '--sha256', report['bundle_sha256'],
                             '--reference', self.reference, '--require-complete',
                             script=detached / AUDIT.name)
        self.assertTrue(checked['trace_only'])
        self.assertEqual(checked['attempts'], report['attempts'])
        self.assertEqual(checked['replayed_updates'], 21)
        self.assertEqual(checked['reference']['matching_rows'], 258)
        self.assertEqual(checked['trace_sha256'], sha256(self.reference.read_bytes()).hexdigest())

    def test_interrupted_review_keeps_the_longest_prefix_and_no_partial_lines(self):
        self.supervise('--crash-after', '149', '--max-restarts', '1', mode='short_retry', code=1)
        record = json.loads(self.history.read_bytes())
        record['attempts'][-1] = {'start': 8}
        self.history.write_text(json.dumps(record))
        with (self.directory / 'attempt-2.log').open('ab') as stream:
            stream.write(b'private partial output')
        self.audit(self.directory, '--export', self.bundle, '--require-complete', ok=False)
        self.assertFalse(self.bundle.exists())
        self.audit(self.directory, '--export', self.bundle)
        self.assertNotIn(b'private', self.bundle.read_bytes())
        checked = self.audit('--bundle', self.bundle, '--reference', self.reference)
        self.assertEqual(checked['status'], 'interrupted')
        self.assertEqual(checked['reference']['matching_rows'], 149)
        self.assertEqual(checked['resume_at'], 129)
        self.assertEqual(checked['replayed_updates'], 4)
        self.assertFalse(checked['attempts'][1]['recorded'])
        self.assertIsNone(checked['trace_sha256'])
        self.audit('--bundle', self.bundle, '--require-complete', ok=False)
        self.rows[140] = 'update=141 sha256=' + 'c' * 64 + '\n'
        self.reference.write_text(''.join(self.rows))
        error = self.audit('--bundle', self.bundle, '--reference', self.reference, ok=False)
        self.assertIn('141', error['error'])

    def test_conflicts_and_failed_verification_never_publish(self):
        import fcntl
        self.supervise()
        fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            result = self.audit(self.directory, '--export', self.bundle, ok=False)
            self.assertIn('in use', result['error'])
        finally:
            os.close(fd)
        self.assertFalse(self.bundle.exists())
        alias = self.root / 'alias'
        alias.symlink_to(self.directory, target_is_directory=True)
        for target in (self.directory / 'copy', alias / 'copy'):
            self.audit(self.directory, '--export', target, ok=False)
            self.assertFalse(target.exists())
        self.bundle.write_bytes(b'original')
        self.audit(self.directory, '--export', self.bundle, ok=False)
        self.assertEqual(self.bundle.read_bytes(), b'original')
        self.bundle.unlink()
        self.reference.write_text('not a trace')
        self.audit(self.directory, '--export', self.bundle, '--reference', self.reference, ok=False)
        self.assertFalse(self.bundle.exists())
        (self.directory / 'checkpoint-4.jls').write_bytes(b'damaged')
        self.audit(self.directory, '--export', self.bundle, ok=False)
        self.assertFalse(self.bundle.exists())

    def test_digest_and_content_validation(self):
        self.supervise('--crash-after', '149')
        self.audit(self.directory, '--export', self.bundle)
        original = self.bundle.read_bytes()
        self.audit('--bundle', self.bundle, '--sha256', '0' * 64, ok=False)
        self.audit('--bundle', self.root, ok=False)
        for data in (original[:-1], original.replace(b'update=10 ', b'update=11 '), b'{}'):
            self.bundle.write_bytes(data)
            self.audit('--bundle', self.bundle, ok=False)

        def changed_case(case):
            review = json.loads(original)['review']
            first, second = review['attempts']
            if case == 'replay':
                second['lines'][0] = 'update=129 sha256=' + 'a' * 64
            elif case == 'gap':
                del first['lines'][10]
            elif case == 'missing':
                review['attempts'].pop()
            elif case == 'boundary':
                second['start'] = 4
            elif case == 'summary':
                second['lines'].pop()
            elif case == 'digest':
                review['trace_sha256'] = '0' * 64
            elif case == 'metadata':
                first['directory'] = '/unwanted'
            elif case == 'interval':
                review['interval'] = True
            return encode(review)

        for case in ('replay', 'gap', 'missing', 'boundary', 'summary', 'digest', 'metadata', 'interval'):
            with self.subTest(case=case):
                self.bundle.write_bytes(changed_case(case))
                result = self.audit('--bundle', self.bundle, ok=False)
                if case == 'replay':
                    self.assertIn('129', result['error'])


if __name__ == '__main__':
    unittest.main()
