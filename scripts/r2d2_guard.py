"""Own one R2D2 learner and clean up its workers if the supervisor disappears."""

from contextlib import contextmanager
import os
import select
import signal
import subprocess
import sys
import time

if __package__:
    from .check_all import stop_process
else:
    from check_all import stop_process


def adopt_workers():
    # Julia's local workers start their own sessions. This process has
    # exactly one learner, so every adopted worker belongs to this attempt.
    import ctypes
    pr_set_child_subreaper = 36
    if ctypes.CDLL(None, use_errno=True).prctl(pr_set_child_subreaper, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), 'could not enable orphan worker cleanup')


def reap_workers():
    """Reap only children of this single-attempt guard after its learner exits."""
    start = time.monotonic()
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid:
            continue
        elapsed = time.monotonic() - start
        if elapsed > 5:
            raise RuntimeError('worker cleanup timed out, refusing to start another learner')
        # Some kernels lack /proc/self/task/*/children. waitid verifies
        # parentage in the kernel. WNOWAIT reserves the child's PID until
        # this single-threaded parent reaps it on the next pass.
        for name in os.listdir('/proc'):
            if not name.isdecimal():
                continue
            try:
                child = int(name)
                if os.waitid(os.P_PID, child, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                    os.kill(child, signal.SIGTERM if elapsed < 1 else signal.SIGKILL)
            except (ChildProcessError, ProcessLookupError):
                continue
        time.sleep(0.05)


def _guard(command, out_fd, lock_fd):
    stopped = False

    def cancel(_signum, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    adopt_workers()
    # The supervisor owns the only writer. Even SIGKILL closes it.
    control = select.poll()
    control.register(0, select.POLLIN)
    if stopped or control.poll(0):
        return
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out_fd,
                             start_new_session=True, pass_fds=(lock_fd,))
    pid_fd = None
    try:
        # Notice completion immediately, even with a short stall timeout.
        # Retain bounded polling on kernels without pidfd support.
        if hasattr(os, 'pidfd_open'):
            try:
                pid_fd = os.pidfd_open(child.pid)
            except OSError:
                pass
            else:
                control.register(pid_fd, select.POLLIN)
        while not stopped and child.poll() is None:
            if any(fd == 0 for fd, _ in control.poll(100)):
                return
        if child.returncode is not None:
            # Report the learner's exact status before cleanup. In particular,
            # a killed guard must never be mistaken for a retryable learner exit.
            try:
                os.write(1, f'{child.returncode}\n'.encode())
            except BrokenPipeError:
                pass
    finally:
        if pid_fd is not None:
            os.close(pid_fd)
        if child.poll() is None:
            stop_process(child)
        reap_workers()


class _Learner:
    def __init__(self, guard):
        self.guard = guard
        self.events = select.poll()
        self.events.register(guard.stdout, select.POLLIN)
        self.returncode = None

    def poll(self):
        try:
            return self.wait(timeout=0)
        except subprocess.TimeoutExpired:
            return None

    def wait(self, timeout):
        if self.returncode is None:
            if not self.events.poll(timeout * 1000):
                raise subprocess.TimeoutExpired('learner', timeout)
            # A single small write from the guard. The learner and its workers
            # inherit neither end of the supervisor's control or status pipes.
            status = os.read(self.guard.stdout.fileno(), 32)
            if not status:
                raise RuntimeError('guard exited without reporting learner status')
            self.returncode = int(status)
        return self.returncode


@contextmanager
def guarded_learner(command, out, err, env, lock_fd):
    """Keep the run lock through cleanup, including after supervisor death."""
    if sys.platform != 'linux':
        child = subprocess.Popen(command, stdout=out, stderr=err, env=env,
                                 start_new_session=(os.name == 'posix'),
                                 pass_fds=() if lock_fd is None else (lock_fd,))
        try:
            yield child
        finally:
            stop_process(child)
        return

    guard = subprocess.Popen(
        [sys.executable, __file__, str(out.fileno()), str(lock_fd), *command],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env,
        start_new_session=True, pass_fds=(out.fileno(), lock_fd))
    try:
        yield _Learner(guard)
    finally:
        guard.stdin.close()
        try:
            # Allow both the learner and adopted workers their cleanup grace.
            if guard.wait(timeout=15) != 0:
                raise RuntimeError(f'guard exit {guard.returncode}, see {err.name}')
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('guard cleanup timed out, refusing to restart') from exc
        finally:
            guard.stdout.close()


if __name__ == '__main__':
    _guard(sys.argv[3:], int(sys.argv[1]), int(sys.argv[2]))
