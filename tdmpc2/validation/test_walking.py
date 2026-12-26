"""Synthetic, offline unit tests for walking diagnostics."""
from pathlib import Path
import csv
import json
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .walking import DT, STEPS, WARMUP, measure
else:
    from walking import DT, STEPS, WARMUP, measure


def episode(speed=1.0, gap=0.2):
    """Idealized upright torso and alternating foot leads, independent of physics."""
    poses = []
    for i in range(STEPS+1):
        x = speed*DT*i
        front = gap/2 if (i//10) % 2 else -gap/2
        pose = [x, .9, x, 1.5, .07] + 30*[0.]
        pose[15] = pose[17] = x+front
        pose[30] = pose[32] = x-front
        poses.append(pose)
    observations = [[1.]+13*[0.]+[1.2]+9*[0.] for _ in poses]
    return dict(task="walker-walk", steps=STEPS, seed=1, model="synthetic", mode="prior",
                actions=[[0.]*6 for _ in range(STEPS)], poses=poses, observations=observations,
                rewards=[1.]*STEPS, score=STEPS)


def set_posture(ep, start, count, height=.5, vertical=1.):
    for i in range(start, start+count):
        obs, pose = ep["observations"][i], ep["poses"][i]
        obs[14], obs[0] = height, vertical
        pose[1], pose[3] = height-.3*vertical, height+.3*vertical


class WalkMetrics(unittest.TestCase):
    def test_recovery_window(self):
        ep = episode()
        set_posture(ep, 0, WARMUP+1)
        row = measure(ep)
        self.assertEqual(row["falls"], 0)
        self.assertEqual(row["distance_m"], 22)
        self.assertEqual(row["speed_m_s"], 1)
        self.assertEqual(row["lead_changes"], 44)
        self.assertEqual(row["tail_lead_changes"], 10)
        self.assertTrue(row["walk_success"])

    def test_failed_initial_rise_counts_once(self):
        ep = episode()
        set_posture(ep, 0, STEPS+1)
        row = measure(ep)
        self.assertEqual(row["falls"], 1)
        self.assertEqual(row["first_fall_step"], WARMUP+1)
        self.assertEqual(row["lead_changes"], 0)
        self.assertFalse(row["walk_success"])

    def test_hysteresis_and_recovery(self):
        ep = episode()
        set_posture(ep, 61, 4)
        set_posture(ep, 80, 5, height=1.2, vertical=0.4)
        set_posture(ep, 89, 8)  # only four intervening stable samples
        set_posture(ep, 102, 5)  # five intervening stable samples
        row = measure(ep)
        self.assertEqual(row["falls"], 2)
        self.assertEqual(row["first_fall_step"], 80)
        self.assertTrue(row["tail_stable"])
        self.assertFalse(row["walk_success"])

    def test_speed_and_gait_both_required(self):
        for ep in (episode(speed=0), episode(speed=-1), episode(gap=.01)):
            row = measure(ep)
            self.assertEqual(row["stable_fraction"], 1)
            self.assertFalse(row["walk_success"])

    def test_final_stop_or_collapse(self):
        ep = episode()
        ep["poses"][-100:] = [ep["poses"][-101]]*100
        row = measure(ep)
        self.assertGreater(row["speed_m_s"], 0.5)
        self.assertEqual(row["tail_speed_m_s"], 0)
        self.assertFalse(row["walk_success"])
        ep = episode()
        set_posture(ep, STEPS, 1)
        row = measure(ep)
        self.assertEqual(row["falls"], 0)
        self.assertFalse(row["tail_stable"])
        self.assertFalse(row["walk_success"])

    def test_pace_and_clearance_are_diagnostics(self):
        ep = episode(speed=3.0)
        for p in ep["poses"][WARMUP+1:]:
            # Left foot is high enough. The right heel touches on every
            # other frame, even though its toe stays clear throughout.
            p[16], p[18], p[19] = .08, .08, .05
            p[31], p[33], p[34] = .07, .07, .05
        for p in ep["poses"][WARMUP+1::2]:
            p[16] = .055
        row = measure(ep)
        self.assertEqual(row["pace_fraction"], 0.)
        self.assertEqual(row["both_feet_clear_fraction"], .5)
        self.assertTrue(row["walk_success"])
        self.assertEqual(measure(episode())["pace_fraction"], 1.)

    def test_invalid_data(self):
        for field, value in (("steps", 450), ("score", 999), ("poses", []),
                             ("actions", [[float("nan")]*6]*STEPS)):
            with self.assertRaises(ValueError):
                measure(dict(episode(), **{field: value}))
        ep = episode()
        ep["poses"][100][1] += .2
        with self.assertRaisesRegex(ValueError, "Torso"):
            measure(ep)

    def test_cli_group_and_seed_safety(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p = root/"trial.json"
            p.write_text(json.dumps(episode()))
            script = Path(__file__).with_name("walking.py")
            command = [sys.executable, str(script), "--group", f"demo={p}"]
            report, data = root/"report.json", root/"data.csv"
            subprocess.run(command+["--json", str(report), "--csv", str(data)],
                           capture_output=True, check=True)
            result = json.loads(report.read_text())
            self.assertEqual(result["groups"]["demo"]["walk_successes"], 1)
            self.assertFalse(result["replayed"])
            with data.open() as source:
                self.assertEqual(list(csv.DictReader(source))[0]["group"], "demo")
            duplicate = subprocess.run(command+command[-2:], capture_output=True, text=True)
            self.assertNotEqual(duplicate.returncode, 0)
            self.assertIn("Duplicate group and seed", duplicate.stderr)


if __name__ == "__main__":
    unittest.main()
