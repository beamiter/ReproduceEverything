"""Exercise both CI handoff commands with the transfer fixture in place of Julia."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

if __package__:
    from . import test_r2d2_transfer as fixture
else:
    import test_r2d2_transfer as fixture

HANDOFF = fixture.ROOT / 'scripts/r2d2_handoff.py'

# Track every launch and allow the expected interruption to be replaced by
# an application error at exactly the same point in training.
WRAPPER = r"""#!/usr/bin/env python3
import os
from pathlib import Path
import runpy
import sys

with Path(__file__).with_name('calls').open('a') as log:
    print(sys.argv[7], file=log)
try:
    runpy.run_path(str(Path(__file__).with_name('learner.py')))
except SystemExit as exc:
    if exc.code == 86 and os.environ['APPLICATION_ERROR'] == '1':
        sys.exit(1)
    raise
"""


@unittest.skipUnless(os.name == 'posix', 'uses an executable fixture and directory locks')
class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'source runner'
        self.target = self.root / 'new runner'
        self.bundle = self.source / 'cue.zip'
        self.julia = self.root / 'fake julia'
        self.julia.write_text(WRAPPER)
        self.julia.chmod(0o700)
        (self.root / 'learner.py').write_text(fixture.LEARNER)
        self.rows = fixture.ARCHIVE.read_bytes().splitlines(keepends=True)[3:27]
        self.reference = self.root / 'reference'
        self.reference.write_bytes(b''.join(self.rows))
        self.calls = self.root / 'calls'

    def command(self, *args, stop=0, error=False, success=True):
        result = subprocess.run(
            [sys.executable, HANDOFF, *args, '--julia', self.julia],
            env=dict(os.environ, STOP_AFTER=str(stop), APPLICATION_ERROR=str(int(error))),
            capture_output=True, timeout=20)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(result.stdout.splitlines()), 1)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(b'Traceback', result.stderr)
        return result.stdout

    def prepare(self):
        output = self.command('prepare', self.source, stop=13)
        digest = sha256(self.bundle.read_bytes()).hexdigest()
        self.assertEqual(output.decode().strip(), digest)
        self.assertEqual(self.calls.read_text().splitlines(), ['0'])
        return digest

    def test_fresh_runner_needs_only_the_archive_and_digest(self):
        digest = self.prepare()
        copy = self.root / 'copied cue.zip'
        copy.write_bytes(self.bundle.read_bytes())
        self.source.rename(self.root / 'offline')
        with zipfile.ZipFile(copy) as archive:
            self.assertEqual(archive.read('attempt-1.log'), b''.join(self.rows[:11]))
        output = self.command('verify', copy, self.target, '--sha256', digest)
        report = json.loads(output)
        self.assertEqual((report['checkpoint'], report['resume_at']), (10, 11))
        self.assertIs(report['byte_identical'], True)
        self.assertEqual(report['max_q_delta_vs_reference'], 0)
        self.assertEqual(report['training_sha256'], sha256(b''.join(self.rows)).hexdigest())
        self.assertEqual((self.target / 'training.log').read_bytes(), b''.join(self.rows))
        self.assertEqual(self.calls.read_text().splitlines(), ['0', '10'])

    def test_prepare_rejects_wrong_exit_or_batch(self):
        # Stopping after batch 12 produces exactly the same checkpoints as 13.
        for batch, error in ((12, False), (13, True), (0, False)):
            with self.subTest(batch=batch, error=error):
                source = self.root / f'run-{batch}'
                self.command('prepare', source, stop=batch, error=error, success=False)
                self.assertFalse((source / 'cue.zip').exists())

    def test_digest_checked_before_starting_the_learner(self):
        digest = self.prepare()
        wrong = ('1' if digest[0] == '0' else '0') + digest[1:]
        for value in (wrong, digest[:-1], 'z' * 64):
            with self.subTest(value=value):
                self.command('verify', self.bundle, self.target, '--sha256', value, success=False)
                self.assertFalse(self.target.exists())
                self.assertEqual(self.calls.read_text().splitlines(), ['0'])

    def test_existing_output_paths_are_preserved(self):
        digest = self.prepare()
        self.command('prepare', self.source, stop=13, success=False)
        self.assertEqual(sha256(self.bundle.read_bytes()).hexdigest(), digest)
        self.target.mkdir()
        sentinel = self.target / 'training.log'
        sentinel.write_bytes(b'prior result')
        self.command('verify', self.bundle, self.target, '--sha256', digest, success=False)
        self.assertEqual(sentinel.read_bytes(), b'prior result')
        self.assertEqual(self.calls.read_text().splitlines(), ['0'])

    def test_rounding_difference_is_accepted_and_reported(self):
        digest = self.prepare()
        # The fourth entry still determines the maximum error.
        self.rows[-2] = self.rows[-2].replace(b'1.404273680526951', b'1.404273680526952')
        self.reference.write_bytes(b''.join(self.rows))
        report = json.loads(self.command('verify', self.bundle, self.target, '--sha256', digest))
        self.assertIs(report['byte_identical'], False)
        self.assertGreater(report['max_q_delta_vs_reference'], 0)
        self.assertEqual(report['training_sha256'], sha256(b''.join(self.rows)).hexdigest())

    def test_verify_rejects_well_formed_but_incorrect_results(self):
        digest = self.prepare()
        changes = (
            (20, self.rows[20].split(b'mean_return=')[0] + b'mean_return=0.0000\n'),
            (-2, b'report_Q_by_cue=[0.0 0.0; 0.0 0.0]\n'),
            (-1, self.rows[-1].replace(b'0.0010734239', b'0.0010734238')),
            (-1, b'visible=2/2 masked=1/2 report_Q_max_error=0.00001\n'),
        )
        for n, (index, row) in enumerate(changes):
            with self.subTest(index=index, row=row):
                rows = self.rows.copy()
                rows[index] = row
                self.reference.write_bytes(b''.join(rows))
                self.command('verify', self.bundle, self.root / f'bad-{n}',
                             '--sha256', digest, success=False)
        self.assertEqual(self.calls.read_text().splitlines(), ['0'] + ['10'] * len(changes))

    def test_near_zero_error_must_match_the_eight_digit_report(self):
        digest = self.prepare()
        for n, (q, report, valid) in enumerate((
            ('1.405', '-1e-13', False),
            ('1.4050000000001', '0', False),
            ('1.4050000000001', '9.9920072e-14', True),
            ('1.405', '0', True),
        )):
            with self.subTest(q=q, report=report):
                rows = self.rows[:22] + [
                    f'report_Q_by_cue=[{q} -0.595; -0.595 1.405]\n'.encode(),
                    f'visible=2/2 masked=1/2 report_Q_max_error={report}\n'.encode()]
                self.reference.write_bytes(b''.join(rows))
                self.command('verify', self.bundle, self.root / f'near-zero-{n}',
                             '--sha256', digest, success=valid)


if __name__ == '__main__':
    unittest.main()
