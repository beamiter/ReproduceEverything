"""Move interrupted cue runs between two private directories without Julia."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[2]
SUPERVISOR = ROOT / 'scripts/r2d2_supervisor.py'
TRANSFER = ROOT / 'scripts/r2d2_transfer.py'
ARCHIVE = ROOT / 'evidence/rl-r2d2/stream.txt'
SPEC = importlib.util.spec_from_file_location('r2d2_archive', TRANSFER.with_name('r2d2_archive.py'))
transport = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(transport)

# Use Julia's checkpoint envelope around a tiny payload that the fixture
# verifies on resume. The transfer tool should never deserialize the state.
LEARNER = r"""#!/usr/bin/env python3
import hashlib
import os
from pathlib import Path
import sys

def checkpoint(batch):
    data = f'cue batch {batch}'.encode()
    return b'R2D2 cue v1 Julia 1.12.6 Flux 0.16.10\n' + hashlib.sha256(data).digest() + data

args = sys.argv[5:]
directory = Path(args[0])
interval, start = map(int, args[1:3])
rows = (Path(__file__).parent / 'reference').read_bytes().splitlines(keepends=True)
if start:
    assert (directory / f'checkpoint-{start}.jls').read_bytes() == checkpoint(start)
else:
    sys.stdout.buffer.write(rows[0])
print('local diagnostic', file=sys.stderr)
for batch in range(start + 1, 21):
    sys.stdout.buffer.write(rows[batch])
    sys.stdout.flush()
    if len(args) == 6:
        with (directory / f'attempt-{args[4]}.progress').open('a') as stream:
            print(batch, file=stream)
    if batch < 20 and batch % interval == 0:
        with (directory / f'checkpoint-{batch}.jls').open('xb') as stream:
            stream.write(checkpoint(batch))
    if batch == int(os.environ['STOP_AFTER']):
        sys.exit(86)
sys.stdout.buffer.write(b''.join(rows[21:]))
"""


@unittest.skipUnless(os.name == 'posix', 'uses executable fixtures and directory locks')
class TransferTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'source run'
        self.bundle = self.root / 'cue run.zip'
        self.target = self.root / 'target run'
        self.julia = self.root / 'fake julia'
        self.julia.write_text(LEARNER)
        self.julia.chmod(0o700)
        self.rows = ARCHIVE.read_bytes().splitlines(keepends=True)[3:27]
        (self.root / 'reference').write_bytes(b''.join(self.rows))

    def supervise(self, directory, *args, stop=0):
        result = subprocess.run(
            [sys.executable, SUPERVISOR, directory, '--julia', self.julia,
             '--max-restarts', '0', *args],
            env=dict(os.environ, STOP_AFTER=str(stop)), capture_output=True, timeout=15)
        if stop:
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(b'restart limit reached after learner exit 86', result.stderr)
            self.assertFalse((directory / 'training.log').exists())
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, b''.join(self.rows))
            self.assertEqual((directory / 'training.log').read_bytes(), result.stdout)

    def transfer(self, action, success=True):
        paths = (self.source, self.bundle) if action == 'export' else (self.bundle, self.target)
        result = subprocess.run([sys.executable, TRANSFER, action, *paths],
                                capture_output=True, timeout=10, umask=0o002)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(b'Traceback', result.stderr)

    def reject_export(self):
        self.transfer('export', success=False)
        self.assertFalse(self.bundle.exists())

    def test_only_committed_rows_move_and_resume_preserves_attempt_numbers(self):
        self.supervise(self.source, '--stall-timeout', '5', stop=8)
        self.supervise(self.source, '--resume', stop=8)  # No new checkpoint.
        self.supervise(self.source, '--resume', stop=13)
        with (self.source / 'attempt-1.progress').open('ab') as stream:
            stream.write(b'9')  # A partial row is not a completed update.
        with (self.source / 'attempt-3.log').open('ab') as stream:
            stream.write(b'arrival=14')
        (self.source / 'unrelated.tmp').write_bytes(b'private data')
        original = {p.name: p.read_bytes() for p in self.source.iterdir()}
        self.transfer('export')
        self.assertEqual({p.name: p.read_bytes() for p in self.source.iterdir()}, original)
        self.assertEqual(self.bundle.stat().st_mode & 0o077, 0)
        expected = {'run.json', 'checkpoint-5.jls', 'checkpoint-10.jls',
                    'attempt-1.log', 'attempt-1.progress', 'attempt-3.log'}
        with zipfile.ZipFile(self.bundle) as bundle:
            self.assertCountEqual(bundle.namelist(), expected | {'manifest.json'})
            self.assertEqual(bundle.read('attempt-1.log'), b''.join(self.rows[:6]))
            self.assertEqual(bundle.read('attempt-1.progress'), b'1\n2\n3\n4\n5\n')
            self.assertEqual(bundle.read('attempt-3.log'), b''.join(self.rows[6:11]))
        self.source.rename(self.root / 'offline')
        self.transfer('import')
        self.assertEqual(self.target.stat().st_mode & 0o077, 0)
        self.assertEqual({p.name for p in self.target.iterdir()}, expected)
        self.supervise(self.target, '--resume', '--stall-timeout', '5')
        self.assertEqual((self.target / 'attempt-4.log').read_bytes(), b''.join(self.rows[11:]))
        self.assertEqual((self.target / 'attempt-4.progress').read_text().splitlines(),
                         list(map(str, range(11, 21))))

    def test_missing_empty_and_completed_runs_are_rejected(self):
        self.transfer('import', success=False)
        self.assertFalse(self.target.exists())
        self.reject_export()
        self.assertFalse(self.source.exists())
        self.supervise(self.source, stop=3)
        self.reject_export()
        self.supervise(self.source, '--resume')
        self.reject_export()

    def test_export_requires_exclusive_access(self):
        import fcntl
        self.supervise(self.source, stop=8)
        fd = os.open(self.source, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.reject_export()
        finally:
            os.close(fd)
        self.transfer('export')

    def test_import_checks_the_separate_digest_before_creating_a_run(self):
        self.supervise(self.source, stop=8)
        self.transfer('export')
        digest = hashlib.sha256(self.bundle.read_bytes()).hexdigest()
        command = [sys.executable, TRANSFER, 'import', self.bundle, self.target, '--sha256']
        bad = subprocess.run([*command, '0' * 64], capture_output=True, timeout=10)
        self.assertEqual(bad.returncode, 1)
        self.assertIn(b'SHA-256', bad.stderr)
        self.assertFalse(self.target.exists())
        good = subprocess.run([*command, digest.upper()], capture_output=True, timeout=10)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertTrue((self.target / 'checkpoint-5.jls').is_file())

    def test_mismatched_identity_and_legacy_runs_cannot_move(self):
        self.supervise(self.source, stop=8)
        path = self.source / 'run.json'
        record = json.loads(path.read_text())
        for field, value in [('source_sha256', '0' * 64), ('platform', 'different')]:
            with self.subTest(field=field):
                path.write_text(json.dumps({**record, field: value}))
                self.reject_export()
        legacy = {'format': 'r2d2-cue-run-v1', 'interval': record['interval'],
                  'attempts': record['attempts']}
        path.write_text(json.dumps(legacy))
        self.reject_export()
        self.supervise(self.source, '--resume')

    def test_export_verifies_all_checkpoints_and_committed_history(self):
        self.supervise(self.source, '--stall-timeout', '5', stop=13)
        for name in ('checkpoint-5.jls', 'checkpoint-10.jls', 'attempt-1.log',
                     'attempt-1.progress'):
            with self.subTest(name=name):
                path = self.source / name
                data = path.read_bytes()
                path.write_bytes(data[:-1] + b'!' if name.endswith('.jls') else b'1\n')
                self.reject_export()
                path.write_bytes(data)
        path = self.source / 'checkpoint-5.jls'
        path.write_bytes(b'invalid header\n' + hashlib.sha256(b'x').digest() + b'x')
        self.reject_export()

    def test_import_revalidates_runs_even_with_a_matching_manifest(self):
        self.supervise(self.source, '--stall-timeout', '5', stop=8)
        self.transfer('export')
        files = transport.read_archive(self.bundle)
        record = json.loads(files['run.json'])
        record['platform'] = 'different'
        for name, data in [('run.json', json.dumps(record).encode()),
                           ('attempt-1.log', self.rows[0]),
                           ('attempt-1.log', files['attempt-1.log'] + self.rows[6]),
                           ('attempt-1.progress', files['attempt-1.progress'] + b'6\n'),
                           ('checkpoint-5.jls', files['checkpoint-5.jls'][:-1])]:
            with self.subTest(name=name):
                self.bundle.unlink()
                transport.write_archive(self.bundle, {**files, name: data})
                self.transfer('import', success=False)
                self.assertFalse(self.target.exists())

    def test_reexport_is_identical_and_cannot_claim_a_reserved_name(self):
        self.supervise(self.source, stop=8)
        for name in ('training.log', 'attempt-2.log', 'checkpoint-10.jls'):
            self.bundle = self.source / name
            self.reject_export()
        self.bundle = self.root / 'first.zip'
        self.transfer('export')
        original = self.bundle.read_bytes()
        self.transfer('import')
        self.source = self.target
        self.bundle = self.root / 'second.zip'
        self.transfer('export')
        self.assertEqual(self.bundle.read_bytes(), original)

    def test_refuse_to_overwrite_existing_targets(self):
        self.supervise(self.source, stop=8)
        self.bundle.write_bytes(b'keep')
        self.transfer('export', success=False)
        self.assertEqual(self.bundle.read_bytes(), b'keep')
        self.bundle.unlink()
        self.transfer('export')
        self.target.mkdir(mode=0o700)
        self.transfer('import', success=False)
        self.assertEqual(list(self.target.iterdir()), [])
        sentinel = self.target / 'run.json'
        sentinel.write_bytes(b'keep')
        self.transfer('import', success=False)
        self.assertEqual(sentinel.read_bytes(), b'keep')


if __name__ == '__main__':
    unittest.main()
