#!/usr/bin/env python3
"""Start/stop the actual CPU provider without a desktop or listening socket.

Requires the WaterLily project to have been instantiated. The test creates no
socket: it exercises the unavailable-consumer path and owns only its direct
Julia child. JULIA selects the executable; no arbitrary process-name cleanup.
"""
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest


PROJECT = Path(__file__).resolve().parents[1]
JULIA = os.environ.get("JULIA", "julia")


class GenericProviderLifecycle(unittest.TestCase):
    def test_absent_consumer_has_no_legacy_file_and_stops_gracefully(self):
        with tempfile.TemporaryDirectory(prefix="dvr-provider-") as directory:
            root = Path(directory)
            frame = root / "must-not-exist.frame"
            log = root / "worker.log"
            with log.open("w") as output:
                child = subprocess.Popen(
                    [JULIA, "--startup-file=no", f"--project={PROJECT}",
                     str(PROJECT / "runner.jl"), "--transport", "desktop-visual",
                     "--device", "cpu", "--case", "wander", "--sim-size", "64",
                     "--fps", "5", "--socket", str(root / "absent.sock"),
                     "--frame-file", str(frame)],
                    stdout=output, stderr=subprocess.STDOUT,
                    env=dict(os.environ, JULIA_NUM_THREADS="2"),
                )
                try:
                    deadline = time.monotonic() + 120
                    while "desktop visual consumer unavailable" not in log.read_text():
                        self.assertIsNone(child.poll(), log.read_text())
                        self.assertLess(time.monotonic(), deadline, log.read_text())
                        time.sleep(0.1)
                    self.assertFalse(frame.exists(), "generic mode created a legacy frame file")
                    self.assertFalse((root / "absent.sock").exists())
                    child.send_signal(signal.SIGINT)
                    self.assertEqual(child.wait(timeout=15), 0, log.read_text())
                    self.assertFalse(frame.exists())
                finally:
                    if child.poll() is None:
                        child.terminate()
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
