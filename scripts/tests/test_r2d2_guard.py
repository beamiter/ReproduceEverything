"""Exercise abrupt supervisor loss under a private Linux child subreaper."""

import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
SUPERVISOR = ROOT / 'scripts/r2d2_supervisor.py'

LEARNER = r"""#!/usr/bin/env python3
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root = Path(__file__).parent
rows = (root / 'reference').read_bytes().splitlines(keepends=True)
if int(sys.argv[-2]) == 5:
    sys.stdout.buffer.write(b''.join(rows[6:]))
    sys.exit(0)

sys.stdout.buffer.write(b''.join(rows[:8]))
sys.stdout.flush()
(Path(sys.argv[-4]) / 'checkpoint-5.jls').write_bytes(b'checkpoint')
worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(12)'],
                          start_new_session=True)
# Hold the guard in its cleanup phase until the competing CLI has returned.
signal.signal(signal.SIGTERM, lambda *_: (root / 'stopping').touch())
(root / 'pids').write_text(f'{os.getppid()} {os.getpid()} {worker.pid}')
(root / 'ready').touch()
deadline = time.monotonic() + 12
while not (root / 'release').exists() and time.monotonic() < deadline:
    time.sleep(0.01)
"""


def wait_for(path):
    deadline = time.monotonic() + 5
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(path)
        time.sleep(0.01)


def check_guard(root):
    # Only this helper adopts orphans, never the test runner or another test.
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0):
        raise RuntimeError('cannot enable child subreaper')
    learner = root / 'learner'
    learner.write_text(LEARNER)
    learner.chmod(0o700)
    rows = (ROOT / 'evidence/rl-r2d2/stream.txt').read_bytes().splitlines(keepends=True)
    reference = b''.join(rows[3:27])
    (root / 'reference').write_bytes(reference)
    run = root / 'run'
    command = [sys.executable, SUPERVISOR, run, '--julia', learner]
    with subprocess.Popen(command) as supervisor:
        try:
            wait_for(root / 'ready')
            guard, actor, worker = map(int, (root / 'pids').read_text().split())
            assert os.getsid(worker) == worker
            supervisor.kill()
            assert supervisor.wait(timeout=3) == -signal.SIGKILL
            wait_for(root / 'stopping')
            busy = subprocess.run([*command, '--resume'], capture_output=True, timeout=3)
            assert busy.returncode and b'in use' in busy.stderr, busy.stderr
            assert not (run / 'attempt-2.log').exists()
            (root / 'release').touch()
            assert os.waitpid(guard, 0) == (guard, 0)
            assert all(not (Path('/proc') / str(pid)).exists() for pid in (actor, worker))
            done = subprocess.run([*command, '--resume'], capture_output=True, timeout=6)
            assert done.returncode == 0 and done.stdout == reference, done.stderr
            assert (run / 'training.log').read_bytes() == reference
        finally:
            (root / 'release').touch()
            if supervisor.poll() is None:
                supervisor.terminate()
                supervisor.wait(timeout=5)
            # Any surviving fixture worker exits on its own bounded timer.
            while True:
                try:
                    os.waitpid(-1, 0)
                except ChildProcessError:
                    break


@unittest.skipUnless(sys.platform == 'linux' and Path('/proc/self').exists(),
                     'uses Linux process adoption')
class GuardTests(unittest.TestCase):
    def test_cleanup_holds_lock_after_supervisor_sigkill(self):
        result = subprocess.run([sys.executable, __file__, '--check'], capture_output=True, timeout=25)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    if sys.argv[1:] == ['--check']:
        with tempfile.TemporaryDirectory() as tmp:
            check_guard(Path(tmp))
    else:
        unittest.main()
